"""Tests for the configurable, from-scratch noise-prediction U-Net."""

import torch

from ddpm.models import AttentionBlock, UNet


def _small_unet(**kwargs):
    """Build a small model that exercises multiple levels on CPU."""
    options = {
        "in_channels": 1,
        "base_channels": 4,
        "channel_mults": (1, 2),
        "num_res_blocks": 1,
        "image_size": 32,
    }
    options.update(kwargs)
    return UNet(**options)


def test_unet_output_shape_matches_mnist_and_cifar_images():
    """The noise head should return the same image shape for one or three channels."""
    timesteps = torch.tensor([0, 7], dtype=torch.long)

    mnist_model = _small_unet()
    mnist_output = mnist_model(torch.randn(2, 1, 32, 32), timesteps)
    cifar_model = _small_unet(in_channels=3)
    cifar_output = cifar_model(torch.randn(2, 3, 32, 32), timesteps)

    assert mnist_output.shape == (2, 1, 32, 32)
    assert cifar_output.shape == (2, 3, 32, 32)


def test_unet_gradients_reach_every_parameter():
    """A normal denoising loss should backpropagate through every model parameter."""
    torch.manual_seed(11)
    model = _small_unet()
    x = torch.randn(2, 1, 32, 32)
    t = torch.tensor([3, 15], dtype=torch.long)

    loss = (model(x, t) - torch.randn_like(x)).square().mean()
    loss.backward()

    missing = [name for name, parameter in model.named_parameters() if parameter.grad is None]
    zero = [
        name
        for name, parameter in model.named_parameters()
        if parameter.grad is not None and not torch.count_nonzero(parameter.grad)
    ]
    assert not missing, f"parameters without gradients: {missing}"
    assert not zero, f"parameters with all-zero gradients: {zero}"


def test_changing_timestep_changes_unet_prediction():
    """The U-Net prediction should depend on its timestep input."""
    torch.manual_seed(13)
    model = _small_unet().eval()
    x = torch.randn(2, 1, 32, 32)

    first = model(x, torch.tensor([0, 0], dtype=torch.long))
    later = model(x, torch.tensor([100, 100], dtype=torch.long))

    assert not torch.allclose(first, later)


def test_unet_config_round_trip_rebuilds_identical_model():
    """Live config should rebuild the same architecture and loaded state."""
    torch.manual_seed(17)
    model = _small_unet(
        attention_resolutions=(16,), dropout=0.15, num_heads=2, num_groups=32
    ).eval()
    config = model.get_config()
    rebuilt = UNet.from_config(config).eval()
    rebuilt.load_state_dict(model.state_dict())
    x = torch.randn(2, 1, 32, 32)
    t = torch.tensor([1, 20], dtype=torch.long)

    assert rebuilt.get_config() == config
    assert torch.allclose(rebuilt(x, t), model(x, t), atol=1e-6)


def test_attention_can_be_enabled_or_disabled_independently():
    """Empty attention resolutions create no attention modules; selected sizes do."""
    without_attention = _small_unet()
    with_attention = _small_unet(attention_resolutions=(16,), num_heads=2)
    x = torch.randn(1, 1, 32, 32)
    t = torch.tensor([4], dtype=torch.long)

    assert not any(isinstance(module, AttentionBlock) for module in without_attention.modules())
    assert with_attention.get_config()["attention_resolutions"] == (16,)
    assert with_attention(x, t).shape == x.shape
    assert without_attention(x, t).shape == x.shape


def test_dropout_default_is_off_and_config_reads_live_dropout():
    """Default dropout is deterministic; a configured probability is serialized."""
    model = _small_unet()
    x = torch.randn(2, 1, 32, 32)
    t = torch.tensor([2, 8], dtype=torch.long)
    model.train()
    train_output = model(x, t)
    model.eval()
    eval_output = model(x, t)

    assert model.get_config()["dropout"] == 0.0
    assert torch.equal(train_output, eval_output)
    assert _small_unet(dropout=0.25).get_config()["dropout"] == 0.25


def test_print_summary_reports_the_live_parameter_count(capsys):
    """The printed total should equal the number of parameters in the model."""
    model = _small_unet()

    count = model.print_summary()
    output = capsys.readouterr().out

    assert count == sum(parameter.numel() for parameter in model.parameters())
    assert f"{count:,}" in output


def test_unet_validates_image_size_for_downsampling_levels():
    """An image size incompatible with repeated stride-2 downsampling fails early."""
    try:
        _small_unet(image_size=31)
    except ValueError as error:
        assert "divisible by 2" in str(error)
    else:
        raise AssertionError("incompatible image size should have been rejected")