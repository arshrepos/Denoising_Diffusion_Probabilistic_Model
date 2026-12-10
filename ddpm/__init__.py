"""
ddpm
====

A Denoising Diffusion Probabilistic Model (Ho et al., 2020, "Denoising Diffusion
Probabilistic Models") implemented from scratch in PyTorch.

Why this package exists
-----------------------
Everything in here is written by hand (noise schedules, forward process, U-Net,
training loop, samplers) so that every formula from the paper can be traced to a
line of code. No `diffusers`, no pretrained weights, no prebuilt U-Net.

Sub-packages
------------
diffusion : noise schedules, the forward (noising) process, the samplers
models    : time embeddings, building blocks, the U-Net denoiser
data      : dataset loaders (MNIST, CIFAR-10), normalized to [-1, 1]
utils     : EMA, checkpointing, seeding, visualization helpers
eval      : FID and classifier-accuracy metrics
scripts   : command line entry points (training, sampling, evaluation, ablation)
"""

__version__ = "0.2.0"  # bumped at the end of every phase
