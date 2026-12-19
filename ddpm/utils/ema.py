"""Exponential moving averages for stable diffusion-model sampling."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, Iterator

import torch
from torch import Tensor, nn


class EMA:
    """Track an exponential moving average of a model's complete state.

    Args:
        model: PyTorch model whose parameters and buffers are tracked.
        decay: weight assigned to the previous average, in [0, 1).

    State:
        ``shadow`` maps state-dict names to detached tensors with the same
        shapes and dtypes as the corresponding model state.

    Why it exists:
        A moving average smooths noisy optimizer updates and generally produces
        more stable images when the reverse diffusion chain is sampled.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        """Create the initial shadow copy from model state tensors.

        Args:
            model: model with state tensors of arbitrary shapes.
            decay: EMA decay coefficient.
        """
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"decay must be in [0, 1), got {decay}")
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: Dict[str, Tensor] = {
            name: value.detach().clone() for name, value in model.state_dict().items()
        }

    def update(self, model: nn.Module) -> None:
        """Update each shadow tensor from the model's current state.

        Args:
            model: model whose state-dict tensors match the tracked shapes.

        Returns:
            None. Floating tensors use the EMA formula; integer buffers are
            copied exactly because averaging counters has no valid meaning.
        """
        current = model.state_dict()
        if current.keys() != self.shadow.keys():
            raise ValueError("model state keys do not match the EMA shadow")
        with torch.no_grad():
            for name, value in current.items():
                if value.shape != self.shadow[name].shape:
                    raise ValueError(f"state shape changed for {name}")
                shadow = self.shadow[name]
                value = value.detach().to(device=shadow.device, dtype=shadow.dtype)
                if shadow.is_floating_point() or shadow.is_complex():
                    shadow.mul_(self.decay).add_(value, alpha=1.0 - self.decay)
                else:
                    shadow.copy_(value)
        self.num_updates += 1

    def copy_to(self, model: nn.Module) -> None:
        """Copy the tracked averages into a model in place.

        Args:
            model: destination model with matching state names and tensor shapes.

        Returns:
            None. The destination model keeps its architecture and receives the
            EMA state values on each destination tensor's device and dtype.
        """
        model_state = model.state_dict()
        if model_state.keys() != self.shadow.keys():
            raise ValueError("model state keys do not match the EMA shadow")
        with torch.no_grad():
            for name, target in model_state.items():
                source = self.shadow[name]
                if target.shape != source.shape:
                    raise ValueError(f"state shape changed for {name}")
                target.copy_(source.to(device=target.device, dtype=target.dtype))

    def state_dict(self) -> dict:
        """Return a checkpoint-safe copy of the EMA metadata and state.

        Returns:
            A dictionary with scalar decay/update metadata and a ``shadow``
            mapping containing cloned tensors of each model-state shape.
        """
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {name: value.detach().clone() for name, value in self.shadow.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore EMA tensors and metadata from a saved state dictionary.

        Args:
            state: mapping returned by :meth:`state_dict`; each shadow tensor
                must have the shape and name of the current EMA state.

        Returns:
            None. The object is updated in place.
        """
        saved = state["shadow"]
        if saved.keys() != self.shadow.keys():
            raise ValueError("saved EMA state keys do not match the current model")
        for name, value in saved.items():
            if value.shape != self.shadow[name].shape:
                raise ValueError(f"saved EMA shape does not match for {name}")
            self.shadow[name] = value.detach().to(
                device=self.shadow[name].device, dtype=self.shadow[name].dtype
            ).clone()
        self.decay = float(state["decay"])
        self.num_updates = int(state.get("num_updates", 0))

    @contextmanager
    def average_parameters(self, model: nn.Module) -> Iterator[None]:
        """Temporarily use the EMA state, restoring the original state on exit.

        Args:
            model: model with state tensors matching this EMA shadow.

        Yields:
            None while the model contains EMA weights; its pre-context state is
            restored even if sampling raises an exception.
        """
        original = {name: value.detach().clone() for name, value in model.state_dict().items()}
        self.copy_to(model)
        try:
            yield
        finally:
            model.load_state_dict(original)