# Denoising Diffusion Probabilistic Model (from scratch)

A DDPM (Ho et al., 2020) written from scratch in PyTorch - no `diffusers`, no
pretrained weights, no prebuilt U-Net. The project is built phase by phase; the
full write-up (plain-language explanation, results tables, limitations) lands in
Phase 7.

## Status

| Phase | Content | State |
|-------|---------|-------|
| 1 | Noise schedule + forward process + MNIST visualization | **done** |
| 2 | U-Net denoiser | not started |
| 3 | Training + DDPM sampler on MNIST | not started |
| 4 | CIFAR-10 | not started |
| 5 | Cosine schedule, DDIM, classifier-free guidance | not started |
| 6 | FID, classifier accuracy, ablation study | not started |
| 7 | Streamlit demo + full README | not started |

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

(On a GPU machine, install the CUDA build of torch instead; the code selects the
device automatically.)

## Phase 1: how to run

Visualize the forward (noising) process on real MNIST digits:

```powershell
.\.venv\Scripts\python.exe -m ddpm.scripts.visualize_forward
```

This downloads MNIST into `data/` and writes
`outputs/forward_process_mnist.png`: one row per digit, one column per
timestep (t = 0, 100, 250, 500, 750, 999). The left column is a clean digit,
the right column is indistinguishable from static.

Run the tests:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## What Phase 1 implements

- `ddpm/diffusion/schedules.py` - the linear beta schedule (1e-4 -> 0.02,
  T = 1000) and the derived constants `alphas`, `alphas_bar`,
  `sqrt(alphas_bar)`, `sqrt(1 - alphas_bar)`, bundled in a `NoiseSchedule`.
- `ddpm/diffusion/forward.py` - `q_sample`, the closed-form shortcut
  `x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise` (paper eq. 4),
  plus the `extract` helper that allows a different `t` per image in a batch.
- `ddpm/data/datasets.py` - MNIST from torchvision's own train/test splits,
  normalized to [-1, 1].
- `ddpm/utils/seed.py` - seeds Python/NumPy/PyTorch and picks CPU or CUDA.
- `ddpm/utils/visualize.py` - headless PNG plotting.
