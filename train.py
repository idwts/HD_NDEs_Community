import argparse
import random
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torch.nn.utils.rnn import pad_sequence
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from tqdm import tqdm
import yaml

from models import create_model


# ============== Dataset ==============

class HiddenStateDataset(Dataset):
    """Dataset for hidden state sequences."""
    
    def __init__(self, hidden_path: str, max_seq_len: int = None):
        self.samples = []
        
        with open(hidden_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                sample = json.loads(line)
                hidden = np.array(sample['hidden'], dtype=np.float32)
                
                if max_seq_len and len(hidden) > max_seq_len:
                    hidden = hidden[:max_seq_len]
                
                self.samples.append({
                    'id': str(sample['id']),
                    'hidden': hidden,
                    'label': int(sample.get('label', -1))
                })
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        return {
            'id': sample['id'],
            'hidden': torch.from_numpy(sample['hidden']).float(),
            'label': torch.tensor(sample['label'], dtype=torch.float32),
            'seq_len': len(sample['hidden'])
        }
    
    @property
    def input_dim(self):
        return self.samples[0]['hidden'].shape[1] if self.samples else 0


def collate_fn(batch):
    """Collate variable-length sequences."""
    ids = [item['id'] for item in batch]
    labels = torch.stack([item['label'] for item in batch])
    seq_lens = torch.tensor([item['seq_len'] for item in batch])
    hidden_padded = pad_sequence([item['hidden'] for item in batch], batch_first=True)
    mask = torch.arange(hidden_padded.size(1)).unsqueeze(0) < seq_lens.unsqueeze(1)
    
    return {'ids': ids, 'hidden': hidden_padded, 'labels': labels, 'seq_lens': seq_lens, 'mask': mask}


# ============== Data Loading ==============
def load_datasets(hidden_dir: str, train_datasets: list, test_datasets: list, train_ratio: float = 0.9, seed: int = 42):
    all_train_samples = []
    test_datasets_dict = {}
    input_dim = None
    
    hidden_dir = Path(hidden_dir)
    
    def get_pair_split_indices(n, ratio, seed):
        rng = random.Random(seed)
        
        if n < 2:
            return list(range(n)), []
            
        num_pairs = n // 2  
        n_train_pairs = int(num_pairs * ratio)
        
        pair_indices = list(range(num_pairs))
        rng.shuffle(pair_indices) 
        
        train_pair_indices = set(pair_indices[:n_train_pairs])
        
        train_indices = []
        test_indices = []
        
        for i in range(num_pairs):
            idx_1 = 2 * i
            idx_2 = 2 * i + 1
            if i in train_pair_indices:
                train_indices.extend([idx_1, idx_2])
            else:
                test_indices.extend([idx_1, idx_2])
                
        return train_indices, test_indices

    
    print("\nLoading training datasets...")
    for name in train_datasets:
        path = hidden_dir / f"{name}.jsonl"
        if not path.exists():
            path = hidden_dir / f"llama2_{name}.jsonl"
        if not path.exists():
            path = hidden_dir / f"llama2-7b_{name}.jsonl"
        if not path.exists():
            print(f"Warning: Training dataset {name} not found, skipping")
            continue
        
        print(f"Loading {name} (train) from {path}...")
        dataset = HiddenStateDataset(str(path))
        if input_dim is None:
            input_dim = dataset.input_dim
        
        n = len(dataset)
        train_indices, _ = get_pair_split_indices(n, train_ratio, seed)
        
        for idx in train_indices:
            all_train_samples.append(dataset.samples[idx])
        print(f"  {name}: total={n}, train={len(train_indices)}")
    
    print("\nLoading testing datasets...")
    for name in test_datasets:
        path = hidden_dir / f"{name}.jsonl"
        if not path.exists():
            path = hidden_dir / f"llama2_{name}.jsonl"
        if not path.exists():
            path = hidden_dir / f"llama2-7b_{name}.jsonl"
        if not path.exists():
            print(f"Warning: Testing dataset {name} not found, skipping")
            continue
        
        print(f"Loading {name} (test) from {path}...")
        dataset = HiddenStateDataset(str(path))
        if input_dim is None:
            input_dim = dataset.input_dim
        
        n = len(dataset)
        _, test_indices = get_pair_split_indices(n, train_ratio, seed)
        
        test_samples = [dataset.samples[idx] for idx in test_indices]
        test_ds = HiddenStateDataset.__new__(HiddenStateDataset)
        test_ds.samples = test_samples
        test_datasets_dict[name] = test_ds
        print(f"  {name}: total={n}, test={len(test_indices)}")
    
    train_dataset = HiddenStateDataset.__new__(HiddenStateDataset)
    train_dataset.samples = all_train_samples
    print(f"\nTotal training samples: {len(train_dataset)}")
    
    return train_dataset, test_datasets_dict, input_dim

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============== Training & Evaluation ==============

def train_epoch(model, loader, optimizer, criterion, device, grad_clip=1.0):
    model.train()
    total_loss, all_preds, all_labels = 0.0, [], []
    
    for batch in tqdm(loader, desc='Training', leave=False):
        hidden = batch['hidden'].to(device)
        labels = batch['labels'].to(device)

        # print(f"Label mean: {labels.float().mean().item():.3f}") 

        seq_lens = batch['seq_lens'].to(device)
        
        optimizer.zero_grad()
        probs = model(hidden, seq_lens)
        loss = criterion(probs, labels)
        loss.backward()
        
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        
        total_loss += loss.item() * len(labels)
        all_preds.extend(probs.detach().cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    print(f"  Label mean: {labels.float().mean():.3f} | Pred mean: {torch.tensor(all_preds).mean():.3f} | Pred std: {torch.tensor(all_preds).std():.3f}")
    auc = roc_auc_score(all_labels, all_preds) if len(set(all_labels)) > 1 else 0.5
    
    return total_loss / len(loader.dataset), auc


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []
    
    for batch in loader:
        hidden = batch['hidden'].to(device)
        labels = batch['labels'].to(device)
        seq_lens = batch['seq_lens'].to(device)
        
        probs = model(hidden, seq_lens)
        loss = criterion(probs, labels)
        
        total_loss += loss.item() * len(labels)
        all_preds.extend(probs.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    all_preds, all_labels = np.array(all_preds), np.array(all_labels)
    
    auc = roc_auc_score(all_labels, all_preds) if len(set(all_labels)) > 1 else 0.5
    acc = accuracy_score(all_labels, (all_preds > 0.5).astype(int))
    f1 = f1_score(all_labels, (all_preds > 0.5).astype(int))
    
    return {
        'loss': total_loss / len(loader.dataset),
        'auc': auc,
        'acc': acc,
        'f1': f1
    }


def evaluate_all_datasets(model, test_datasets, criterion, device, batch_size):
    results = {}
    
    print("\n" + "=" * 60)
    print("Evaluation on each dataset:")
    print("=" * 60)
    
    for name, dataset in test_datasets.items():
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, 
                           collate_fn=collate_fn, num_workers=4, pin_memory=True)
        metrics = evaluate(model, loader, criterion, device)
        results[name] = metrics
        
        print(f"{name:15s} | AUC: {metrics['auc']:.4f} | Acc: {metrics['acc']:.4f} | F1: {metrics['f1']:.4f}")
    
    avg_auc = np.mean([r['auc'] for r in results.values()])
    avg_acc = np.mean([r['acc'] for r in results.values()])
    avg_f1 = np.mean([r['f1'] for r in results.values()])
    
    print("-" * 60)
    print(f"{'Average':15s} | AUC: {avg_auc:.4f} | Acc: {avg_acc:.4f} | F1: {avg_f1:.4f}")
    print("=" * 60)
    
    results['average'] = {'auc': avg_auc, 'acc': avg_acc, 'f1': avg_f1}
    
    return results


# ============== Main ==============

def main():
    parser = argparse.ArgumentParser(description='Train HD-NDEs')
    parser.add_argument('--de_type', type=str, required=True, choices=['ode', 'cde', 'sde'])
    parser.add_argument('--hidden_dir', type=str, required=True, help='Directory containing hidden state files')
    parser.add_argument('--train_datasets', type=str, nargs='+', required=True,
                        help='Dataset names to use for training')
    parser.add_argument('--test_datasets', type=str, nargs='+', required=True,
                        help='Dataset names to use for testing')
    parser.add_argument('--config', type=str, default='config.yaml')
    parser.add_argument('--save_dir', type=str, default='ckpts')
    parser.add_argument('--train_ratio', type=float, default=0.9, help='Train/test split ratio')
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--max_epoch', type=int, default=50)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--eval_only', action='store_true', help='Only evaluate, no training')
    args = parser.parse_args()

    # Load config
    config = yaml.safe_load(open(args.config)) if Path(args.config).exists() else {}
    config.update({k: v for k, v in vars(args).items() if v is not None})
    
    set_seed(config.get('seed', 42))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Train Datasets: {args.train_datasets}")
    print(f"Test Datasets: {args.test_datasets}")
    print(f"Train/Test split: {args.train_ratio:.0%}/{1-args.train_ratio:.0%}")
    
    # Setup save directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_dir = Path(args.save_dir) / f"{args.de_type}_{args.test_datasets}_{timestamp}"
    save_dir.mkdir(parents=True, exist_ok=True) 
    
    # Load datasets
    print("\n" + "=" * 60)
    print("Loading datasets...")
    print("=" * 60)
    train_dataset, test_datasets, input_dim = load_datasets(
        hidden_dir=args.hidden_dir, 
        train_datasets=args.train_datasets, 
        test_datasets=args.test_datasets, 
        train_ratio=args.train_ratio, 
        seed=args.seed
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=4, pin_memory=True
    )
    
    val_dataset = HiddenStateDataset.__new__(HiddenStateDataset)
    val_dataset.samples = []
    for dataset in test_datasets.values():
        val_dataset.samples.extend(dataset.samples)
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=4, pin_memory=True
    )
    
    
    # Create model
    model = create_model(args.de_type, input_dim, config).to(device)
    print(f"\nModel: {args.de_type.upper()}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Save config
    yaml.dump(config, open(save_dir / 'config.yaml', 'w'))
    
    criterion = nn.BCELoss()
    
    # Eval only mode
    if args.eval_only:
        if args.resume:
            ckpt = torch.load(args.resume, map_location=device)
            model.load_state_dict(ckpt['model'])
            print(f"Loaded checkpoint: {args.resume}")
        results = evaluate_all_datasets(model, test_datasets, criterion, device, args.batch_size)
        json.dump(results, open(save_dir / 'eval_results.json', 'w'), indent=2)
        return
    
    # Training setup
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=config.get('weight_decay', 1e-5))
    scheduler = CosineAnnealingLR(optimizer, T_max=args.max_epoch)
    
    # Resume
    start_epoch, best_auc = 0, 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt['epoch'] + 1
        best_auc = ckpt.get('best_auc', 0.0)
        print(f"Resumed from epoch {start_epoch}")
    
    # Training loop
    patience, patience_limit = 0, config.get('early_stopping', 10)
    
    print("\n" + "=" * 60)
    print("Training...")
    print("=" * 60)
    
    for epoch in range(start_epoch, args.max_epoch):
        print(f"\nEpoch {epoch + 1}/{args.max_epoch}")
        
        train_loss, train_auc = train_epoch(
            model, train_loader, optimizer, criterion, device, config.get('grad_clip', 1.0)
        )
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        
        print(f"  Train - Loss: {train_loss:.4f}, AUC: {train_auc:.4f}")
        print(f"  Val   - Loss: {val_metrics['loss']:.4f}, AUC: {val_metrics['auc']:.4f}, Acc: {val_metrics['acc']:.4f}")
        
        # Save checkpoint
        ckpt = {
            'epoch': epoch,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'best_auc': best_auc,
            'config': config
        }
        torch.save(ckpt, save_dir / 'last.ckpt')
        
        if val_metrics['auc'] > best_auc:
            best_auc = val_metrics['auc']
            best_metrics = val_metrics.copy()
            best_epoch = epoch + 1
            ckpt = {
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'best_auc': best_auc,
                'best_metrics': best_metrics, 
                'best_epoch': best_epoch,     
                'config': config
            }
            torch.save(ckpt, save_dir / 'best.ckpt')
            print(f"  ★ New best AUC: {best_auc:.4f}")
            patience = 0
        else:
            patience += 1
        
        if patience >= patience_limit:
            print(f"\nEarly stopping at epoch {epoch + 1}")
            break
    
    # Final evaluation on each dataset
    print("\n" + "=" * 60)
    print("Final Results (Best Model)")
    print("=" * 60)
    
    best_ckpt = torch.load(save_dir / 'best.ckpt', map_location=device)
    best_metrics = best_ckpt.get('best_metrics', {})
    best_epoch = best_ckpt.get('best_epoch', 'N/A')
    
    print(f"Best Epoch: {best_epoch}")
    print(f"Val AUC:    {best_metrics.get('auc', 'N/A'):.4f}" if isinstance(best_metrics.get('auc'), float) else f"Val AUC:    N/A")
    print(f"Val Acc:    {best_metrics.get('acc', 'N/A'):.4f}" if isinstance(best_metrics.get('acc'), float) else f"Val Acc:    N/A")
    print(f"Val F1:     {best_metrics.get('f1', 'N/A'):.4f}" if isinstance(best_metrics.get('f1'), float) else f"Val F1:     N/A")
    print(f"Val Loss:   {best_metrics.get('loss', 'N/A'):.4f}" if isinstance(best_metrics.get('loss'), float) else f"Val Loss:   N/A")
    print("=" * 60)
    
    results = {
        'best_epoch': best_epoch,
        'best_metrics': best_metrics,
        'config': {k: str(v) if isinstance(v, Path) else v for k, v in config.items()}
    }
    json.dump(results, open(save_dir / 'results.json', 'w'), indent=2)
    print(f"\nResults saved to {save_dir}")


if __name__ == '__main__':
    main()