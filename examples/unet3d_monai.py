"""Trace a 3-level 3D Medical U-Net with cutaway and export SVG, PDF, and TikZ.

Run from the repository root:
    uv run python examples/unet3d_monai.py
"""

from pathlib import Path

import torch
from torch import nn

from cutaway import draw


def double_conv3d(channels_in: int, channels_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(channels_in, channels_out, kernel_size=3, padding=1),
        nn.BatchNorm3d(channels_out),
        nn.ReLU(),
        nn.Conv3d(channels_out, channels_out, kernel_size=3, padding=1),
        nn.BatchNorm3d(channels_out),
        nn.ReLU(),
    )


class UNet3D(nn.Module):
    """Canonical 3-level 3D U-Net for volumetric segmentation (C, D, H, W)."""

    def __init__(self, channels_in: int = 1, classes: int = 2, base_channels: int = 16):
        super().__init__()
        c = base_channels
        self.encoder1 = double_conv3d(channels_in, c)
        self.encoder2 = double_conv3d(c, c * 2)
        self.encoder3 = double_conv3d(c * 2, c * 4)
        self.pool = nn.MaxPool3d(kernel_size=2)
        self.bottleneck = double_conv3d(c * 4, c * 8)

        self.upconv3 = nn.ConvTranspose3d(c * 8, c * 4, kernel_size=2, stride=2)
        self.decoder3 = double_conv3d(c * 8, c * 4)
        self.upconv2 = nn.ConvTranspose3d(c * 4, c * 2, kernel_size=2, stride=2)
        self.decoder2 = double_conv3d(c * 4, c * 2)
        self.upconv1 = nn.ConvTranspose3d(c * 2, c, kernel_size=2, stride=2)
        self.decoder1 = double_conv3d(c * 2, c)
        self.head = nn.Conv3d(c, classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.encoder1(x)
        e2 = self.encoder2(self.pool(e1))
        e3 = self.encoder3(self.pool(e2))
        x = self.bottleneck(self.pool(e3))
        x = self.decoder3(torch.cat([e3, self.upconv3(x)], dim=1))
        x = self.decoder2(torch.cat([e2, self.upconv2(x)], dim=1))
        x = self.decoder1(torch.cat([e1, self.upconv1(x)], dim=1))
        return self.head(x)


def main() -> None:
    model = UNet3D(channels_in=1, classes=2)

    # Optional: if MONAI is installed (`pip install monai`), you can trace its UNet directly:
    # from monai.networks.nets import UNet as MonaiUNet
    # model = MonaiUNet(
    #     spatial_dims=3,
    #     in_channels=1,
    #     out_channels=2,
    #     channels=(16, 32, 64, 128),
    #     strides=(2, 2, 2),
    #     num_res_units=2,
    # )

    figure = draw(
        model,
        input_size=(1, 16, 32, 32),
        title="3D Medical U-Net",
        show_kernels=True,
    )

    out_dir = Path(__file__).resolve().parent
    for filename in ("unet3d.svg", "unet3d.pdf", "unet3d.tex"):
        path = figure.save(out_dir / filename)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
