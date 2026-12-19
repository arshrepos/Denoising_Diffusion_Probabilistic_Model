import torch
from ddpm.models.unet import UNet

for attn in [(), (16,), (8,), (16, 8)]:
    model = UNet(
        in_channels=1,
        base_channels=64,
        channel_mults=(1, 2, 2),
        attention_resolutions=attn,
        image_size=32,
    )
    x = torch.randn(4, 1, 32, 32)
    t = torch.randint(0, 1000, (4,))
    y = model(x, t)
    total = sum(p.numel() for p in model.parameters())
    print(f"attention={attn}: output {tuple(y.shape)}, params {total:,}")