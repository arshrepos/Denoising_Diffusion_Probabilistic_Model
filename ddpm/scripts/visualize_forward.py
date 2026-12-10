"""
Phase 1 deliverable: show the forward diffusion process on real MNIST digits.

Loads a few MNIST images, noises each of them to t = 0, 100, 250, 500, 750, 999
with the closed-form q_sample, and writes the result to a PNG.

Run it with:

    python -m ddpm.scripts.visualize_forward
    python -m ddpm.scripts.visualize_forward --num-images 8 --seed 1

What you should see: the first column is a clean digit, the last column is
indistinguishable from static. That is the visual proof that the schedule and
eq. (4) are implemented correctly.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import torch

from ddpm.data.datasets import get_mnist_dataset
from ddpm.diffusion.forward import q_sample
from ddpm.diffusion.schedules import make_noise_schedule
from ddpm.utils.seed import get_device, seed_everything
from ddpm.utils.visualize import plot_forward_process

# The noise levels asked for in Phase 1.
DEFAULT_TIMESTEPS: List[int] = [0, 100, 250, 500, 750, 999]


def parse_args() -> argparse.Namespace:
    """Define and parse the command line options of this script.

    Returns:
        Namespace with: num_images, timesteps, timesteps_total, seed,
        data_root, out, device.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-images", type=int, default=4,
                        help="how many MNIST digits to show (one per row)")
    parser.add_argument("--timesteps", type=int, nargs="+", default=DEFAULT_TIMESTEPS,
                        help="which t values to visualize (one per column)")
    parser.add_argument("--timesteps-total", type=int, default=1000,
                        help="T, the length of the diffusion process")
    parser.add_argument("--schedule", type=str, default="linear",
                        help="beta schedule name (Phase 1: only 'linear')")
    parser.add_argument("--seed", type=int, default=0,
                        help="random seed (controls the sampled noise)")
    parser.add_argument("--data-root", type=str, default="data",
                        help="where MNIST is downloaded to / read from")
    parser.add_argument("--out", type=str, default="outputs/forward_process_mnist.png",
                        help="path of the PNG to write")
    parser.add_argument("--device", type=str, default="auto",
                        help="'auto', 'cpu' or 'cuda'")
    return parser.parse_args()


def main() -> Path:
    """Build and save the forward-process figure.

    Returns:
        Path of the written PNG.

    Tensor shapes along the way:
        x0    : (N, 1, 28, 28) clean digits in [-1, 1]
        t     : (N,)           one timestep value, the same for the whole column
        rows  : (N, K, 1, 28, 28) image i noised to timestep k
    """
    args = parse_args()
    seed = seed_everything(args.seed)
    device = get_device(args.device)
    print(f"[visualize_forward] seed={seed} device={device}")

    schedule = make_noise_schedule(
        schedule=args.schedule,
        timesteps=args.timesteps_total,
        device=device,
    )
    print(f"[visualize_forward] schedule config: {schedule.get_config()}")

    # Take the first N images of the official MNIST train split. They are not
    # shuffled, so the figure is reproducible for a given --num-images.
    dataset = get_mnist_dataset(root=args.data_root, train=True, download=True)
    x0 = torch.stack([dataset[i][0] for i in range(args.num_images)]).to(device)
    labels = [int(dataset[i][1]) for i in range(args.num_images)]
    print(f"[visualize_forward] x0 shape={tuple(x0.shape)} labels={labels}")

    columns = []
    for t_value in args.timesteps:
        # Same t for every image in this column; shape (N,) as q_sample expects.
        t = torch.full((x0.shape[0],), t_value, dtype=torch.long, device=device)
        x_t = q_sample(x0=x0, t=t, schedule=schedule)  # (N, 1, 28, 28)
        print(
            f"[visualize_forward] t={t_value:4d}  "
            f"alpha_bar={float(schedule.alphas_bar[t_value]):.6f}  "
            f"mean={float(x_t.mean()):+.4f}  std={float(x_t.std()):.4f}"
        )
        columns.append(x_t)

    # (K, N, C, H, W) -> (N, K, C, H, W): one row per image, one column per t.
    rows = torch.stack(columns, dim=1)

    out_path = plot_forward_process(
        rows=rows,
        timesteps=args.timesteps,
        out_path=args.out,
        title=f"MNIST forward process ({args.schedule} schedule, T={args.timesteps_total})",
    )
    print(f"[visualize_forward] wrote {out_path.resolve()}")
    return out_path


if __name__ == "__main__":
    main()
