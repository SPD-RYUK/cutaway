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


class SqueezeThenLinear(nn.Module):
    """Drops the 1x1 size after global pooling with squeeze(), which also drops a batch of one."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3)
        self.fc = nn.Linear(16, 10)

    def forward(self, x):
        x = nn.functional.adaptive_avg_pool2d(self.conv(x), 1)
        return self.fc(torch.squeeze(x))


class ViewThenLinear(SqueezeThenLinear):
    """Flattens everything, batch included."""

    def forward(self, x):
        x = nn.functional.adaptive_avg_pool2d(self.conv(x), 1)
        return self.fc(x.view(-1))


class SequenceFirst(nn.Module):
    """Hands a linear layer a (length, batch, channels) tensor, as recurrent code does."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(3, 8, 3)
        self.fc = nn.Linear(8, 16)

    def forward(self, x):
        return self.fc(self.conv(x).permute(2, 0, 1))


class Tokens(nn.Module):
    """Turns an image into a list of positions with .mT, then works on the channels."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3)
        self.fc = nn.Linear(8, 16)

    def forward(self, x):
        return self.fc(self.conv(x).flatten(2).mT)


class ParallelBranches(nn.Module):
    """Four identical convolutions side by side."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 8, 3, padding=1)
        self.branches = nn.ModuleList([nn.Conv2d(8, 4, 3, padding=1) for _ in range(4)])

    def forward(self, x):
        x = self.stem(x)
        return torch.cat([branch(x) for branch in self.branches], dim=1)


class PartialConv(nn.Module):
    """Convolves half of the channels and writes the result back into a slice."""

    def __init__(self, in_place):
        super().__init__()
        self.in_place = in_place
        self.stem = nn.Conv2d(3, 8, 3, padding=1)
        self.conv = nn.Conv2d(4, 4, 3, padding=1)
        self.head = nn.Conv2d(8, 2, 1)

    def forward(self, x):
        x = self.stem(x).clone()
        if self.in_place:
            x[:, :4].add_(self.conv(x[:, :4]))
        else:
            x[:, :4] = self.conv(x[:, :4])
        return self.head(x)


class SqueezeExcite(nn.Module):
    """Scales each channel by a weight worked out from the whole image."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(8, 8, 3, padding=1)
        self.reduce = nn.Conv2d(8, 2, 1)
        self.expand = nn.Conv2d(2, 8, 1)

    def forward(self, x):
        x = self.conv(x)
        weights = nn.functional.adaptive_avg_pool2d(x, 1)
        weights = self.expand(nn.functional.relu(self.reduce(weights)))
        return x * torch.sigmoid(weights)


class Dilated(nn.Module):
    """A dilated convolution block, as in temporal convolution networks."""

    def __init__(self, dilation, *, functional=False):
        super().__init__()
        self.dilation = dilation
        self.conv = nn.Conv1d(4, 4, 3, padding=dilation, dilation=dilation)
        self.relu = nn.ReLU()
        self.functional = functional

    def forward(self, x):
        if not self.functional:
            return self.relu(self.conv(x))
        d = self.dilation
        return self.relu(nn.functional.conv1d(x, self.conv.weight, padding=d, dilation=d))


class Hourglass(nn.Module):
    """Halves the size, convolves and doubles it again."""

    def __init__(self):
        super().__init__()
        self.down = nn.MaxPool2d(2)
        self.conv = nn.Conv2d(4, 4, 3, padding=1)
        self.up = nn.Upsample(scale_factor=2)

    def forward(self, x):
        return self.up(self.conv(self.down(x)))


class SplitBranch(nn.Module):
    """A side branch that itself splits in two, beside a longer main line."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 8, 3, padding=1)
        self.deep = nn.Sequential(*[nn.Conv2d(8, 8, 3, padding=1) for _ in range(5)])
        self.first = nn.Conv2d(8, 4, 1)
        self.left = nn.Conv2d(4, 4, (1, 3), padding=(0, 1))
        self.right = nn.Conv2d(4, 4, (3, 1), padding=(1, 0))

    def forward(self, x):
        x = self.stem(x)
        side = self.first(x)
        side = torch.cat([self.left(side), self.right(side)], dim=1)
        return torch.cat([self.deep(x), side], dim=1)


class Towers(nn.Module):
    """Two deep encoders side by side, joined at the end."""

    def __init__(self):
        super().__init__()
        self.first, self.second = (
            nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1),
                *[nn.Conv2d(16, 16, 3, padding=1) for _ in range(8)],
            )
            for _ in range(2)
        )

    def forward(self, x):
        return torch.cat([self.first(x), self.second(x)], dim=1)


class AlwaysUpdates(nn.Module):
    """Calls batch_norm with training=True, which updates the statistics even in eval mode."""

    mean: torch.Tensor
    var: torch.Tensor

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3)
        self.register_buffer("mean", torch.zeros(4))
        self.register_buffer("var", torch.ones(4))

    def forward(self, x):
        return nn.functional.batch_norm(self.conv(x), self.mean, self.var, training=True)


class ShrinkingShortcut(nn.Module):
    """A CIFAR ResNet "option A" block: the shortcut skips pixels and pads channels."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1)

    def forward(self, x):
        out = self.conv2(nn.functional.relu(self.conv1(x)))
        identity = nn.functional.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, 8, 8))
        return out + identity


class AddBack(nn.Module):
    """A convolution whose input is added back to its output."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(8, 8, 3, padding=1)

    def forward(self, x):
        return x + self.conv(x)
