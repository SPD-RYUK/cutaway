"""Extra gallery architectures showcasing 3D volumetric and 1D signal tracing."""

import torch
from torch import nn


def double_conv_3d(channels_in: int, channels_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(channels_in, channels_out, 3, padding=1),
        nn.BatchNorm3d(channels_out),
        nn.ReLU(),
        nn.Conv3d(channels_out, channels_out, 3, padding=1),
        nn.BatchNorm3d(channels_out),
        nn.ReLU(),
    )


class UNet3D(nn.Module):
    """Three steps down, three steps back up, with a 3D skip connection at every level."""

    def __init__(self, channels_in: int = 1, classes: int = 2, base_channels: int = 16):
        super().__init__()
        c = base_channels
        self.encoder1 = double_conv_3d(channels_in, c)
        self.encoder2 = double_conv_3d(c, c * 2)
        self.encoder3 = double_conv_3d(c * 2, c * 4)
        self.pool = nn.MaxPool3d(2)
        self.bottleneck = double_conv_3d(c * 4, c * 8)
        self.upconv3 = nn.ConvTranspose3d(c * 8, c * 4, 2, stride=2)
        self.decoder3 = double_conv_3d(c * 8, c * 4)
        self.upconv2 = nn.ConvTranspose3d(c * 4, c * 2, 2, stride=2)
        self.decoder2 = double_conv_3d(c * 4, c * 2)
        self.upconv1 = nn.ConvTranspose3d(c * 2, c, 2, stride=2)
        self.decoder1 = double_conv_3d(c * 2, c)
        self.head = nn.Conv3d(c, classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.encoder1(x)
        e2 = self.encoder2(self.pool(e1))
        e3 = self.encoder3(self.pool(e2))
        x = self.bottleneck(self.pool(e3))
        x = self.decoder3(torch.cat([e3, self.upconv3(x)], dim=1))
        x = self.decoder2(torch.cat([e2, self.upconv2(x)], dim=1))
        x = self.decoder1(torch.cat([e1, self.upconv1(x)], dim=1))
        return self.head(x)


class _ResidualBlock1D(nn.Module):
    """Two 1D convolutions with batch norm, ReLU, and a residual shortcut."""

    def __init__(self, channels_in: int, channels_out: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(channels_in, channels_out, kernel_size, padding=padding)
        self.norm1 = nn.BatchNorm1d(channels_out)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(channels_out, channels_out, kernel_size, padding=padding)
        self.norm2 = nn.BatchNorm1d(channels_out)
        self.shortcut: nn.Module = (
            nn.Identity()
            if channels_in == channels_out
            else nn.Sequential(
                nn.Conv1d(channels_in, channels_out, 1),
                nn.BatchNorm1d(channels_out),
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class AudioCNN1D(nn.Module):
    """Residual 1D convolutional network for audio or time-series classification."""

    def __init__(self, channels_in: int = 1, classes: int = 10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(channels_in, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.block1 = _ResidualBlock1D(32, 32)
        self.pool1 = nn.MaxPool1d(2)
        self.block2 = _ResidualBlock1D(32, 64)
        self.pool2 = nn.MaxPool1d(2)
        self.block3 = _ResidualBlock1D(64, 64)
        self.pool3 = nn.MaxPool1d(2)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.flatten = nn.Flatten()
        self.head = nn.Linear(64, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.pool1(self.block1(x))
        x = self.pool2(self.block2(x))
        x = self.pool3(self.block3(x))
        x = self.flatten(self.global_pool(x))
        return self.head(x)


__all__ = ["AudioCNN1D", "UNet3D"]
