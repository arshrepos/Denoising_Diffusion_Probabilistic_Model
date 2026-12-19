"""Tests for the moving-average weights used during DDPM sampling."""

import torch
from torch import nn

from ddpm.utils.ema import EMA


def test_ema_weights_differ_from_raw_weights_after_updates():
    """EMA should smooth optimizer updates instead of duplicating raw weights."""
    model = nn.Linear(3, 2)
    ema = EMA(model, decay=0.5)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(2.0)
    ema.update(model)

    assert ema.num_updates == 1
    assert any(
        not torch.equal(value, ema.shadow[name])
        for name, value in model.state_dict().items()
    )


def test_zero_decay_copies_the_latest_model_state():
    """A zero decay is a useful identity case for the EMA update formula."""
    model = nn.Linear(3, 2)
    ema = EMA(model, decay=0.0)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_()
    ema.update(model)

    assert all(
        torch.equal(value, ema.shadow[name])
        for name, value in model.state_dict().items()
    )


def test_ema_context_restores_original_parameters_after_sampling():
    """Temporarily copying EMA weights must leave the raw model unchanged later."""
    model = nn.Linear(3, 2)
    ema = EMA(model, decay=0.5)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(1.0)
    ema.update(model)
    original = {name: value.clone() for name, value in model.state_dict().items()}

    with ema.average_parameters(model):
        assert any(
            not torch.equal(value, original[name])
            for name, value in model.state_dict().items()
        )

    assert all(torch.equal(value, original[name]) for name, value in model.state_dict().items())