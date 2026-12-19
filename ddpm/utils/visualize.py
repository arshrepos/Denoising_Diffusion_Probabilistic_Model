"""
Plotting helpers.

Everything the project produces for human eyes (noising strips in Phase 1,
sample grids and loss curves in Phase 3) is written to a PNG file, never shown
in an interactive window, so the same code works in a terminal, in a notebook
and on a headless Colab/Kaggle machine.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")  # headless backend: render to file, never to a window

import matplotlib.pyplot as plt  # noqa: E402  (must come after use("Agg"))
import numpy as np  # noqa: E402
from torch import Tensor  # noqa: E402


def to_displayable(image: Tensor) -> np.ndarray:
    """Convert one model-space image tensor into something matplotlib can show.

    Args:
        image: (C, H, W) tensor in model space, i.e. nominally in [-1, 1].
            Noisy images can fall outside that range, so values are clamped.

    Returns:
        numpy array of shape (H, W) for C == 1 or (H, W, C) for C == 3, with
        values in [0, 1].

    Why it exists:
        The whole project works in [-1, 1]; images must be mapped back to
        [0, 1] exactly once, in one place, or the plots silently lie about
        brightness.
    """
    if image.ndim != 3:
        raise ValueError(f"expected a (C, H, W) tensor, got shape {tuple(image.shape)}")

    # [-1, 1] -> [0, 1]; clamp because x_t at large t has tails beyond [-1, 1].
    img = (image.detach().float().cpu() + 1.0) / 2.0
    img = img.clamp(0.0, 1.0).numpy()

    if img.shape[0] == 1:
        return img[0]              # (H, W) grayscale
    return np.transpose(img, (1, 2, 0))  # (H, W, C) RGB


def plot_forward_process(
    rows: Tensor,
    timesteps: Sequence[int],
    out_path: str | Path,
    title: str = "Forward diffusion process q(x_t | x_0)",
) -> Path:
    """Save a grid showing several images at several noise levels.

    Args:
        rows: (N, K, C, H, W) tensor, where N is the number of source images
            and K == len(timesteps) is the number of noise levels; rows[i, j]
            is image i noised to timesteps[j].
        timesteps: the K timestep values, used as column titles.
        out_path: where to write the PNG (parent directories are created).
        title: figure title.

    Returns:
        The Path that was written.

    Why it exists:
        This is the Phase 1 deliverable and the first visual sanity check of
        the whole project: the left column must look like clean digits and the
        right column like pure static.
    """
    if rows.ndim != 5:
        raise ValueError(f"expected (N, K, C, H, W), got shape {tuple(rows.shape)}")
    n_images, n_steps = rows.shape[0], rows.shape[1]
    if n_steps != len(timesteps):
        raise ValueError(
            f"rows has {n_steps} columns but {len(timesteps)} timesteps were given"
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        n_images,
        n_steps,
        figsize=(1.4 * n_steps, 1.5 * n_images),
        squeeze=False,  # always index axes[i][j], even for a single row
    )
    for i in range(n_images):
        for j in range(n_steps):
            ax = axes[i][j]
            ax.imshow(to_displayable(rows[i, j]), cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(f"t={timesteps[j]}", fontsize=10)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)  # free the figure: scripts can produce many of these
    return out_path


def save_image_grid(
    images: Tensor,
    out_path: str | Path,
    title: str = "Generated samples",
    columns: int = 4,
) -> Path:
    """Save a batch of model-space images as a compact PNG grid.

    Args:
        images: (B, C, H, W) generated image tensor, normally in [-1, 1].
        out_path: destination PNG path; parent folders are created as needed.
        title: text shown above the grid.
        columns: desired number of images in each row.

    Returns:
        Path to the generated PNG.

    Why it exists:
        Sample grids provide a quick visual check during training and are easier
        to compare between checkpoints than interactive displays.
    """
    if images.ndim != 4:
        raise ValueError(f"expected (B, C, H, W), got shape {tuple(images.shape)}")
    if images.shape[0] < 1 or columns < 1:
        raise ValueError("images and columns must both be non-empty")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = (images.shape[0] + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(1.8 * columns, 1.8 * rows), squeeze=False)
    for index, ax in enumerate(axes.flat):
        if index < images.shape[0]:
            ax.imshow(to_displayable(images[index]), cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_loss_curve(losses: Sequence[float], out_path: str | Path) -> Path:
    """Plot the training loss values in update order and save them as a PNG.

    Args:
        losses: sequence of scalar loss values (one per optimizer update).
        out_path: destination PNG path; parent folders are created as needed.

    Returns:
        Path to the generated PNG.

    Why it exists:
        A persistent loss plot makes optimization progress inspectable after a
        run and complements the visual sample grids.
    """
    if not losses:
        raise ValueError("losses must contain at least one value")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(losses) + 1), losses)
    ax.set_xlabel("Optimizer step")
    ax.set_ylabel("MSE noise-prediction loss")
    ax.set_title("Training loss")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
