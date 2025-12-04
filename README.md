# HD-NDEs: Neural Differential Equations for Hallucination Detection

This repository is the community implementation version of this paper **"HD-NDEs: Neural Differential Equations for Hallucination Detection in LLMs"**.

This paper proposes a novel framework that treats the generation of Large Language Model (LLM) hidden states as a continuous dynamic system. By modeling the trajectory of hidden states using Neural Differential Equations, effectively capture the internal uncertainty evolution to detect hallucinations.

## Models Implemented

This repository includes the implementation of the three core variations proposed in the paper:

1.  **Neural ODEs (Ordinary Differential Equations):** Models the deterministic evolution of the latent state based on the initial token embedding.
2.  **Neural CDEs (Controlled Differential Equations):** Incorporates the token sequence as a continuous control path to drive the state evolution.
3.  **Neural SDEs (Stochastic Differential Equations):** Introduces stochastic noise to model the uncertainty inherent in the generation process.

## Usage

You can train and evaluate the models using `train.py`. You need to specify the differential equation type (`ode`, `cde`, or `sde`) and the path to your processed hidden states.

### Training Examples

**1. Neural ODE:**
```bash
python train.py \
    --de_type ode \
    --hidden_dir ./data/hidden_states \
    --train_datasets companies cities \
    --test_datasets inventions \
    --batch_size 32 \
    --lr 1e-3
```

**2. Neural CDE:**
```bash
python train.py \
    --de_type cde \
    --hidden_dir ./data/hidden_states \
    --train_datasets companies cities \
    --test_datasets inventions \
    --batch_size 32
```

**3. Neural SDE:**
```bash
python train.py \
    --de_type sde \
    --hidden_dir ./data/hidden_states \
    --train_datasets companies cities \
    --test_datasets inventions \
    --batch_size 32
```

## Citation


```bibtex
@article{li2025hd,
  title={HD-NDEs: Neural Differential Equations for Hallucination Detection in LLMs},
  author={Li, Qing and Geng, Jiahui and Chen, Zongxiong and Zhu, Derui and Wang, Yuxia and Ma, Congbo and Lyu, Chenyang and Karray, Fakhri},
  journal={arXiv preprint arXiv:2506.00088},
  year={2025}
}
