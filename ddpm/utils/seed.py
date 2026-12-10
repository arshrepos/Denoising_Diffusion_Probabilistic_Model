"""
Reproducibility helpers: random seeding and automatic device selection.

Diffusion models are stochastic from end to end (the noise, the timesteps, the
data order, the samples). Without a logged seed, no result in this project
could be reproduced or honestly compared against another variant.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int = 0, deterministic: bool = False) -> int:
    """Seed Python, NumPy and PyTorch (CPU and CUDA) with one number.

    Args:
        seed: the seed to use. Must be >= 0.
        deterministic: if True, also force cuDNN into deterministic mode. This
            makes GPU runs bit-reproducible but can be noticeably slower, so it
            is off by default and only switched on for experiments that need it.

    Returns:
        The seed that was applied, so callers can log it and store it in the
        checkpoint (engineering rule 2 and 5).

    Why it exists:
        One call at the top of every script guarantees that the seed is set the
        same way everywhere, instead of each script seeding a different subset
        of the random number generators.
    """
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")

    # PYTHONHASHSEED affects set/dict ordering in subprocesses (e.g. dataloader
    # workers), so it is set too for full reproducibility.
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # no-op when CUDA is unavailable

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    return seed


def get_device(prefer: str = "auto") -> torch.device:
    """Pick the compute device automatically.

    Args:
        prefer: "auto" picks CUDA when available and falls back to CPU;
            any other value ("cpu", "cuda", "cuda:0", ...) is used as-is.

    Returns:
        A torch.device object.

    Why it exists:
        The project must run unchanged as a CPU smoke test and as a real GPU
        run on Colab/Kaggle; the choice should never be hardcoded in a script.
    """
    if prefer != "auto":
        return torch.device(prefer)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
