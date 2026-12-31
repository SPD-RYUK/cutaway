import pytest
import torch
from models import (
    ChannelsLast,
    Residual,
    SkipTower,
    TinyCNN,
    TinyUNet,
    TwoHeads,
    TwoStages,
    Wrapped,
)
from torch import nn
from torchvision.models import resnet18, resnet50, vgg16
from torchvision.ops import Permute

from cutaway.group import group
from cutaway.trace import trace


def diagram(model, size=(3, 224, 224), **options):
    return group(trace(model, size), **options)


def stage_names(d):
    return list(dict.fromkeys(b.stage for b in d.blocks))


def test_norm_and_activation_fold_into_conv():
    d = diagram(TinyCNN(), (3, 32, 32))
    assert [b.kind for b in d.blocks] == ["input", "conv", "pool", "conv", "pool", "linear"]
    b = d.blocks[1]
    assert (b.channels, b.size, b.activation) == (8, (32, 32), "ReLU")


def test_residual_is_one_identity_shortcut():
    d = diagram(Residual(), (3, 16, 16))
    (link,) = d.shortcuts
    assert d.blocks[link.target].kind == "add" and link.label == ""


def test_unet_skip_ends_at_concat():
    d = diagram(TinyUNet(), (1, 32, 32))
    (link,) = d.shortcuts
    assert d.blocks[link.target].kind == "concat"


def test_resnet18_collapses_identical_blocks():
    assert max(b.repeat for b in diagram(resnet18()).blocks) == 2


def test_vgg_single_layers_stay_separate():
    assert sum(b.kind == "conv" for b in diagram(vgg16()).blocks) == 13


def test_resnet50_stays_readable():
    d = diagram(resnet50())
    assert sum(b.kind not in ("add", "concat") for b in d.blocks) <= 30
    # One entry per residual block drawn: how many real blocks it stands for.
    assert [b.repeat for b in d.blocks if b.kind == "add"] == [1, 2, 1, 3, 1, 5, 1, 2]


def test_collapse_can_be_turned_off():
    d = diagram(resnet18(), collapse=False)
    assert {b.repeat for b in d.blocks} == {1}
    assert sum(b.kind == "conv" for b in d.blocks) == 17


def test_shortcut_through_layers_says_what_they_are():
    labels = [link.label for link in diagram(resnet18()).shortcuts]
    assert labels == ["", "1×1 conv, 128", "", "1×1 conv, 256", "", "1×1 conv, 512", ""]


def test_stages_are_named_after_their_modules():
    assert stage_names(diagram(resnet18())) == [
        "input",
        "conv1",
        "layer1",
        "layer2",
        "layer3",
        "layer4",
        "avgpool",
        "fc",
    ]


def test_stages_that_share_a_module_are_numbered():
    assert stage_names(diagram(vgg16())) == [
        "stage 1",
        "stage 2",
        "stage 3",
        "stage 4",
        "stage 5",
        "avgpool",
        "classifier",
    ]


def test_blocks_whose_outputs_are_used_again_do_not_collapse():
    d = diagram(SkipTower(), (3, 8, 8))
    assert {b.repeat for b in d.blocks} == {1}
    assert len(d.shortcuts) == 2


def test_repeats_inside_a_repeated_stage_are_not_multiplied():
    # Two stages of (unit, unit, other). Folding the stages too would claim 4 units then 2 others.
    d = diagram(TwoStages(), (3, 8, 8))
    assert [b.repeat for b in d.blocks] == [1, 1, 2, 1, 2, 1]


def test_activation_that_changes_the_shape_keeps_its_own_block():
    d = diagram(nn.Sequential(nn.Conv2d(3, 8, 3), nn.GLU(dim=1)), (3, 8, 8))
    assert [(b.kind, b.channels) for b in d.blocks] == [("input", 3), ("conv", 8), ("act", 4)]


def test_output_branch_that_is_not_drawn_is_reported():
    with pytest.warns(UserWarning, match="output"):
        d = diagram(TwoHeads(), (3, 8, 8))
    assert [b.channels for b in d.blocks] == [3, 4, 2]


def test_stage_without_a_dominant_module_is_numbered():
    # The U-Net's last stage is up, cat, merge and head: no single name describes it.
    assert stage_names(diagram(TinyUNet(), (1, 32, 32))) == ["down", "bottom", "stage 3"]


def channels_and_sizes(d):
    return [(b.kind, b.channels, b.size) for b in d.blocks]


def test_channels_are_read_correctly_when_moved_to_the_end():
    assert channels_and_sizes(diagram(ChannelsLast(), (3, 8, 8))) == [
        ("input", 3, (8, 8)),
        ("conv", 8, (8, 8)),
        ("concat", 16, (8, 8)),
        ("linear", 4, (8, 8)),
    ]


def test_layers_that_only_rearrange_are_not_blocks():
    model = nn.Sequential(
        nn.Conv2d(3, 8, 3), Permute([0, 2, 3, 1]), nn.Linear(8, 16), Permute([0, 3, 1, 2])
    )
    assert channels_and_sizes(diagram(model, (3, 10, 10))) == [
        ("input", 3, (10, 10)),
        ("conv", 8, (8, 8)),
        ("linear", 16, (8, 8)),
    ]


@pytest.mark.parametrize(
    "move",
    [
        lambda x: x.permute([0, 2, 3, 1]),
        lambda x: x.transpose(1, 3),
        lambda x: torch.movedim(x, 1, -1),
        lambda x: x.swapaxes(1, 2).swapaxes(2, 3),
    ],
)
def test_channels_are_followed_through_every_kind_of_move(move):
    model = Wrapped(nn.Conv2d(3, 8, 3), lambda x: torch.cat([move(x)] * 2, dim=-1))
    last = diagram(model, (3, 8, 8)).blocks[-1]
    assert (last.kind, last.channels, last.size) == ("concat", 16, (6, 6))


def test_numbered_modules_do_not_name_stages():
    # nn.Sequential calls its layers "0", "1", "2", which says nothing on a figure.
    model = nn.Sequential(nn.Conv2d(3, 8, 3), nn.MaxPool2d(2), nn.Conv2d(8, 16, 3))
    assert stage_names(diagram(model, (3, 32, 32))) == ["input", "stage 1", "stage 2", "stage 3"]
