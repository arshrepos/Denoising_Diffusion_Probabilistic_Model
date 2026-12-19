# Denoising Diffusion Probabilistic Model (from scratch)

A DDPM (Ho et al., 2020) written from scratch in PyTorch - no `diffusers`, no
pretrained weights, no prebuilt U-Net. The project is built phase by phase; the
full write-up (plain-language explanation, results tables, limitations) lands in
Phase 7.

## Status

| Phase | Content | State |
|-------|---------|-------|
| 1 | Noise schedule + forward process + MNIST visualization | **done** |
| 2 | U-Net denoiser | **done** |
| 3 | Training + DDPM sampler on MNIST | **done** |
| 4 | CIFAR-10 | **done** |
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
- `ddpm/data/datasets.py` - MNIST (and, from Phase 4, CIFAR-10) from
  torchvision's own train/test splits, normalized to [-1, 1].
- `ddpm/utils/seed.py` - seeds Python/NumPy/PyTorch and picks CPU or CUDA.
- `ddpm/utils/visualize.py` - headless PNG plotting.

## Phase 3: MNIST training and sampling

The model is trained to predict the exact noise added to each clean image
(Ho et al. 2020, eq. 14). The default `configs/mnist.yaml` uses the requested
32x32 MNIST U-Net, Adam at `2e-4`, gradient clipping at `1.0`, and EMA decay
`0.999`. Training uses only torchvision's official MNIST training split.
Checkpoints include raw and EMA weights, the live model config, resolved
training config, completed epoch, and random seed. Generated sample grids are
saved in `outputs/samples/`; the latest loss plot is `outputs/loss_curve.png`.

Run the complete tiny CPU smoke pipeline locally (downloads MNIST only if it is
not already available):

```powershell
python -m ddpm.scripts.train --config configs/mnist.yaml --smoke --device cpu --seed 42
python -m ddpm.scripts.sample outputs/last.pt --out outputs/samples/smoke_final.png --device cpu --seed 42
```

For full training in Colab, first make the project files available in the
notebook and set its working directory to the project root, then run:

```python
!python -m pip install -r requirements.txt
!python -m ddpm.scripts.train --config configs/mnist.yaml --device cuda --seed 42
!python -m ddpm.scripts.sample outputs/last.pt --out outputs/samples/final.png --device cuda --seed 42
```

Training supports `--resume outputs/last.pt` to continue from its last completed
epoch and `--overfit_batch [N]` to repeatedly train on a fixed set of images
(default `N=16`, with loss printed every 20 updates). Use `--overfit_steps N` to
set the number of overfit updates. `--epochs N` sets the total target epoch.

The checkpoint itself supplies the architecture and diffusion schedule used by
the standalone sampler; it always generates with EMA weights.

## Phase 4: CIFAR-10

CIFAR-10 reuses the exact same training script; only the config changes. The
dataset is selected by the config key `data.name` (`mnist` or `cifar10`), which
`ddpm/data/datasets.py:get_dataset` turns into the right torchvision dataset. If
`data.name` is missing, MNIST is used, so older configs keep working.

`configs/cifar10.yaml` uses 3 channels at 32x32, base channels 64, channel
multipliers `[1, 2, 2, 2]`, 2 res blocks per level, self-attention at resolution
16 and dropout 0.1 - an 8,885,763-parameter U-Net. Training uses batch size 128,
Adam at `2e-4`, 100 epochs, EMA decay 0.999, gradient clipping 1.0, and saves a
checkpoint and sample grid every 10 epochs. The official train split gets random
horizontal flips; the test split is never augmented.

Tiny CPU smoke run (downloads CIFAR-10 into `data/` the first time):

```powershell
python -m ddpm.scripts.train --config configs/cifar10.yaml --smoke --device cpu --seed 42
python -m ddpm.scripts.sample outputs/last.pt --out outputs/samples/cifar10_smoke.png --device cpu --seed 42
```

Full training on Colab:

```python
!python -m ddpm.scripts.train --config configs/cifar10.yaml --device cuda --seed 42
!python -m ddpm.scripts.sample outputs/last.pt --out outputs/samples/cifar10_final.png --device cuda --seed 42
```
