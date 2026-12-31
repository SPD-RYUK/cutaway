"""U-Net (Ronneberger et al., 2015), with padding and batch norm as it is usually written now."""

import torch
from torch import nn


def double_conv(channels_in: int, channels_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, 3, padding=1),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
        nn.Conv2d(channels_out, channels_out, 3, padding=1),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
    )


class UNet(nn.Module):
    """Four steps down, four steps back up, with a shortcut across at every level."""

    def __init__(self, channels_in: int = 1, classes: int = 2):
        super().__init__()
        self.encoder1 = double_conv(channels_in, 64)
        self.encoder2 = double_conv(64, 128)
        self.encoder3 = double_conv(128, 256)
        self.encoder4 = double_conv(256, 512)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = double_conv(512, 1024)
        self.upconv4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.decoder4 = double_conv(1024, 512)
        self.upconv3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.decoder3 = double_conv(512, 256)
        self.upconv2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.decoder2 = double_conv(256, 128)
        self.upconv1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.decoder1 = double_conv(128, 64)
        self.head = nn.Conv2d(64, classes, 1)

    def forward(self, x):
        e1 = self.encoder1(x)
        e2 = self.encoder2(self.pool(e1))
        e3 = self.encoder3(self.pool(e2))
        e4 = self.encoder4(self.pool(e3))
        x = self.bottleneck(self.pool(e4))
        x = self.decoder4(torch.cat([e4, self.upconv4(x)], dim=1))
        x = self.decoder3(torch.cat([e3, self.upconv3(x)], dim=1))
        x = self.decoder2(torch.cat([e2, self.upconv2(x)], dim=1))
        x = self.decoder1(torch.cat([e1, self.upconv1(x)], dim=1))
        return self.head(x)
