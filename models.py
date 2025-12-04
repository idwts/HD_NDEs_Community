import torch
import torch.nn as nn
from torchdiffeq import odeint_adjoint
import torchcde
import torchsde
from typing import Optional, List


def build_mask(seq_lens: Optional[torch.Tensor], seq_len: int, device) -> Optional[torch.Tensor]:
    if seq_lens is None:
        return None
    return torch.arange(seq_len, device=device).unsqueeze(0) < seq_lens.unsqueeze(1)


def masked_mean(x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is None:
        return x.mean(dim=1)
    mask_f = mask.unsqueeze(-1).float()
    denom = mask_f.sum(dim=1).clamp(min=1.0)
    return (x * mask_f).sum(dim=1) / denom


# ============== Building Blocks ==============

class MLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int, 
                 num_layers: int, activation: str = 'relu', output_activation: Optional[str] = None):
        super().__init__()
        act_map = {'relu': nn.ReLU(), 'tanh': nn.Tanh(), 'silu': nn.SiLU(), 'softplus': nn.Softplus()}
        act_fn = act_map.get(activation, nn.ReLU())
        
        layers: List[nn.Module] = [nn.Linear(input_dim, hidden_dim), act_fn]
        for _ in range(max(0, num_layers - 2)):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), act_fn])
        layers.append(nn.Linear(hidden_dim, output_dim))
        if output_activation:
            layers.append(act_map.get(output_activation, nn.Identity()))
        
        self.net = nn.Sequential(*layers)
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TrajectoryAggregator(nn.Module):
    def __init__(self, latent_dim: int, method: str = 'last'):
        super().__init__()
        self.method = method
        if method == 'attention':
            self.attn = nn.Sequential(
                nn.Linear(latent_dim, latent_dim // 2),
                nn.Tanh(),
                nn.Linear(latent_dim // 2, 1)
            )
    
    def forward(self, z: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.method == 'last':
            if mask is not None:
                idx = mask.sum(dim=1).clamp(min=1).long() - 1
                return z[torch.arange(z.size(0), device=z.device), idx]
            return z[:, -1]
        
        if self.method == 'mean':
            return masked_mean(z, mask)
        
        if self.method == 'attention':
            scores = self.attn(z).squeeze(-1)
            if mask is not None:
                scores = scores.masked_fill(~mask, float('-inf'))
            weights = torch.softmax(scores, dim=1).unsqueeze(-1)
            return (z * weights).sum(dim=1)
        
        raise ValueError(f"Unknown aggregation: {self.method}")


# ============== Neural ODE ==============

class ODEFunc(nn.Module):
    def __init__(self, latent_dim: int, hidden_dim: int, num_layers: int, activation: str):
        super().__init__()
        self.net = MLP(latent_dim + 1, latent_dim, hidden_dim, num_layers, activation)
    
    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        t_expanded = t.expand(z.size(0), 1)
        return self.net(torch.cat([z, t_expanded], dim=-1))


class NeuralODE(nn.Module):
    """
    z(t) = z(0) + ∫₀ᵗ f(s, z(s); θf) ds
    z(0) = h(y; θh)
    """
    def __init__(self, input_dim: int = 1024, latent_dim: int = 128, hidden_dim: int = 256,
                 num_layers: int = 10, activation: str = 'tanh', solver: str = 'rk4',
                 step_size: float = 1.0, aggregation: str = 'last'):
        super().__init__()
        self.solver = solver
        self.step_size = step_size
        
        self.encoder = MLP(input_dim, latent_dim, hidden_dim, 3, 'relu')
        
        self.ode_func = ODEFunc(latent_dim, hidden_dim, num_layers, activation)
        
        self.aggregator = TrajectoryAggregator(latent_dim, aggregation)
        
        self.classifier = nn.Sequential(nn.Linear(latent_dim, 1), nn.Sigmoid())
    
    def forward(self, x: torch.Tensor, seq_lens: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        device = x.device
        
        mask = build_mask(seq_lens, seq_len, device)
        
        # z(0) = h(y; θh) = encoder(mean_pool(y))
        pooled = masked_mean(x, mask)  # (batch, input_dim)
        z0 = self.encoder(pooled)       # (batch, latent_dim)
        
        # t = 0, 1, ..., n
        t = torch.linspace(0, seq_len - 1, seq_len, device=device)
        
        # ODE: z(t) = z(0) + ∫ f(s, z(s)) ds
        z_traj = odeint_adjoint(
            self.ode_func, z0, t,
            method=self.solver,
            options={'step_size': self.step_size}
        )
        # z_traj: (seq_len, batch, latent_dim) -> (batch, seq_len, latent_dim)
        z_traj = z_traj.permute(1, 0, 2)
        
        # z* = k(z; θk)
        z_star = self.aggregator(z_traj, mask)
        
        # P(ξ=1|o) = c(z*)
        return self.classifier(z_star).squeeze(-1)


# ============== Neural CDE ==============

class CDEFunc(nn.Module):
    def __init__(self, control_dim: int, latent_dim: int, hidden_dim: int, 
                 num_layers: int, activation: str):
        super().__init__()
        self.control_dim = control_dim
        self.latent_dim = latent_dim
        self.net = MLP(latent_dim, latent_dim * control_dim, hidden_dim, num_layers, activation, 'tanh')
    
    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        batch_size = z.size(0)
        return self.net(z).view(batch_size, self.latent_dim, self.control_dim)



# ============== 修复 NeuralCDE 类 ==============

class NeuralCDE(nn.Module):
    """
    z(t) = z(0) + ∫₀ᵗ f(s, z(s); θf) dY(s)
    z(0) = h(y; θh)
    Y(t) = hermite cubic spline of (y0, y1, ..., yn)
    """
    def __init__(self, input_dim: int = 1024, latent_dim: int = 128, hidden_dim: int = 256,
                 num_layers: int = 8, activation: str = 'relu', solver: str = 'rk4',
                 step_size: float = 1.0, aggregation: str = 'last'):
        super().__init__()
        self.solver = solver
        self.step_size = step_size
        
        control_dim = input_dim + 1
        self.encoder = MLP(input_dim, latent_dim, hidden_dim, 3, 'relu')
        self.cde_func = CDEFunc(control_dim, latent_dim, hidden_dim, num_layers, activation)
        self.classifier = nn.Sequential(nn.Linear(latent_dim, 1), nn.Sigmoid())
    
    def forward(self, x: torch.Tensor, seq_lens: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        device = x.device
        dtype = x.dtype
        
        mask = build_mask(seq_lens, seq_len, device)
        
        if mask is not None:
            last_idx = seq_lens.clamp(min=1) - 1
            batch_idx = torch.arange(batch_size, device=device)
            last_state = x[batch_idx, last_idx].unsqueeze(1).expand(-1, seq_len, -1)
            x_filled = torch.where(mask.unsqueeze(-1), x, last_state)
        else:
            x_filled = x
        
        time_channel = torch.linspace(0, 1, seq_len, device=device, dtype=dtype)
        time_channel = time_channel.view(1, seq_len, 1).expand(batch_size, -1, -1)
        Y = torch.cat([time_channel, x_filled], dim=-1)
        
        coeffs = torchcde.hermite_cubic_coefficients_with_backward_differences(Y)
        Y_path = torchcde.CubicSpline(coeffs)
        
        pooled = masked_mean(x, mask)
        z0 = self.encoder(pooled)
        
        t_span = torch.tensor([0.0, 1.0], device=device, dtype=dtype)
        
        z_traj = torchcde.cdeint(
            X=Y_path,
            z0=z0,
            func=self.cde_func,
            t=t_span,
            method=self.solver,
            options={'step_size': self.step_size}
        )
        
        z_final = z_traj[:, -1, :]  # (Batch, Latent)
        
        return self.classifier(z_final).squeeze(-1)


# ============== Neural SDE ==============
class SDEFunc(nn.Module):
    sde_type = 'ito'
    noise_type = 'diagonal'
    
    def __init__(self, latent_dim: int, hidden_dim: int, 
                 drift_layers: int, diffusion_layers: int, activation: str):
        super().__init__()
        self.drift = MLP(latent_dim, latent_dim, hidden_dim, drift_layers, activation)
        self.diffusion = MLP(latent_dim, latent_dim, hidden_dim // 2, diffusion_layers, activation, 'softplus')
    
    def f(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.drift(z)
    
    def g(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.diffusion(z)


class NeuralSDE(nn.Module):
    """
    z(t) = z(0) + ∫₀ᵗ f(s, z(s); θf) ds + ∫₀ᵗ g(s, z(s); θg) dW(s)
    z(0) = h(y; θh)
    """
    def __init__(self, input_dim: int = 1024, latent_dim: int = 128, hidden_dim: int = 256,
                 drift_layers: int = 10, diffusion_layers: int = 4, activation: str = 'relu',
                 solver: str = 'euler', step_size: float = 1.0, aggregation: str = 'last'):
        super().__init__()
        self.solver = solver
        self.step_size = step_size
        
        # h(y; θh)
        self.encoder = MLP(input_dim, latent_dim, hidden_dim, 3, 'relu')
        
        # f, g
        self.sde_func = SDEFunc(latent_dim, hidden_dim, drift_layers, diffusion_layers, activation)
        
        # k(θk)
        self.aggregator = TrajectoryAggregator(latent_dim, aggregation)
        
        # c(θc)
        self.classifier = nn.Sequential(nn.Linear(latent_dim, 1), nn.Sigmoid())
    
    def forward(self, x: torch.Tensor, seq_lens: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        device = x.device
        
        mask = build_mask(seq_lens, seq_len, device)
        
        # z(0) = h(y; θh)
        pooled = masked_mean(x, mask)
        z0 = self.encoder(pooled)
        
        # 时间点
        t = torch.linspace(0, seq_len - 1, seq_len, device=device)
        
        # 求解 SDE
        z_traj = torchsde.sdeint(
            self.sde_func, z0, t,
            method=self.solver,
            dt=self.step_size
        )
        z_traj = z_traj.permute(1, 0, 2)
        
        z_star = self.aggregator(z_traj, mask)
        
        return self.classifier(z_star).squeeze(-1)


# ============== Model Factory ==============

def create_model(de_type: str, input_dim: int, config: dict) -> nn.Module:
    common = {
        'input_dim': input_dim,
        'latent_dim': config.get('latent_dim', 128),
        'hidden_dim': config.get('hidden_dim', 256),
        'aggregation': config.get('aggregation', 'last')
    }
    
    if de_type == 'ode':
        cfg = config.get('ode', {})
        return NeuralODE(
            **common,
            num_layers=cfg.get('f_layers', 10),
            activation=cfg.get('activation', 'tanh'),
            solver=cfg.get('solver', 'rk4'),
            step_size=cfg.get('step_size', 1.0)
        )
    
    if de_type == 'cde':
        cfg = config.get('cde', {})
        return NeuralCDE(
            **common,
            num_layers=cfg.get('f_layers', 8),
            activation=cfg.get('activation', 'relu'),
            solver=cfg.get('solver', 'rk4'),
            step_size=cfg.get('step_size', 1.0)
        )
    
    if de_type == 'sde':
        cfg = config.get('sde', {})
        return NeuralSDE(
            **common,
            drift_layers=cfg.get('drift_layers', 10),
            diffusion_layers=cfg.get('diffusion_layers', 4),
            activation=cfg.get('activation', 'relu'),
            solver=cfg.get('solver', 'euler'),
            step_size=cfg.get('step_size', 1.0)
        )
    
    raise ValueError(f"Unknown DE type: {de_type}")