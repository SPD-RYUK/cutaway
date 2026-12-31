"""Small models that the tests draw. Each one exercises a different shape of network."""

import torch
from torch import nn


class TinyCNN(nn.Module):
    """A straight line of layers."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, 3, padding=1)
        self.bn = nn.BatchNorm2d(8)
        self.relu1 = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, 10)

    def forward(self, x):
        x = self.pool(self.relu1(self.bn(self.conv1(x))))
        x = self.avgpool(self.relu2(self.conv2(x)))
        return self.fc(torch.flatten(x, 1))


class Residual(nn.Module):
    """One ResNet-style shortcut: the stem's output is added back in later."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 8, 3, padding=1)
        self.conv1 = nn.Conv2d(8, 8, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(8)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(8, 8, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(8)

    def forward(self, x):
        identity = self.stem(x)
        out = self.relu(self.bn1(self.conv1(identity)))
        out = self.bn2(self.conv2(out))
        out += identity
        return self.relu(out)


class HandWrittenConv(nn.Module):
    """A convolution called as a function, not through nn.Conv2d."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(4, 1, 3, 3))

    def forward(self, x):
        return nn.functional.conv2d(x, self.weight, padding=1)


class Wrapped(nn.Module):
    """Passes another model's output through ``fn``, to return it in an unusual container."""

    def __init__(self, model, fn):
        super().__init__()
        self.model = model
        self.fn = fn

    def forward(self, x):
        return self.fn(self.model(x))


class TinyUNet(nn.Module):
    """One U-Net level: shrink, grow back, and join with the early features."""

    def __init__(self):
        super().__init__()
        self.down = nn.Conv2d(1, 8, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.bottom = nn.Conv2d(8, 16, 3, padding=1)
        self.up = nn.ConvTranspose2d(16, 8, 2, stride=2)
        self.merge = nn.Conv2d(16, 8, 3, padding=1)
        self.head = nn.Conv2d(8, 2, 1)

    def forward(self, x):
        skip = self.down(x)
        x = self.up(self.bottom(self.pool(skip)))
        x = self.merge(torch.cat([skip, x], dim=1))
        return self.head(x)


class TwoHeads(nn.Module):
    """One shared layer and two separate outputs."""

    def __init__(self):
        super().__init__()
        self.body = nn.Conv2d(3, 4, 3)
        self.first = nn.Conv2d(4, 2, 1)
        self.second = nn.Conv2d(4, 5, 1)

    def forward(self, x):
        x = self.body(x)
        return self.first(x), self.second(x)


class Unit(nn.Module):
    """A small building block that keeps the shape, made to be repeated."""

    def __init__(self, kernel=3):
        super().__init__()
        self.conv = nn.Conv2d(4, 4, kernel, padding=kernel // 2)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.conv(x))


class SkipTower(nn.Module):
    """Identical blocks whose outputs are all used again at the end."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 4, 3, padding=1)
        self.blocks = nn.ModuleList([Unit(), Unit(), Unit()])

    def forward(self, x):
        x = self.stem(x)
        outputs = []
        for block in self.blocks:
            x = block(x)
            outputs.append(x)
        return torch.cat(outputs, dim=1)


class TwoStages(nn.Module):
    """Two identical stages, each made of two equal units and one with a different kernel."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 4, 3, padding=1)
        self.stages = nn.Sequential(*[nn.Sequential(Unit(), Unit(), Unit(1)) for _ in range(2)])

    def forward(self, x):
        return self.stages(self.stem(x))


class ChannelsLast(nn.Module):
    """Moves the channels to the last position, as ConvNeXt does, and works on them there."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.fc = nn.Linear(16, 4)

    def forward(self, x):
        x = self.conv(x).permute(0, 2, 3, 1)  # (1, 8, 8, 8): sizes alone can't tell which is which
        x = torch.cat([x, x], dim=3)  # 16 channels, in the last position
        return self.fc(x).permute(0, 3, 1, 2)


class FunctionalRelu(nn.Module):
    """A convolution followed by ReLU called as a function."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(8, 8, 3)

    def forward(self, x):
        return nn.functional.relu(self.conv(x))
