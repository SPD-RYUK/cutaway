from collections import OrderedDict

import pytest
import torch
from models import (
    AddBack,
    ChannelsLast,
    Dilated,
    Hourglass,
    ParallelBranches,
    PartialConv,
    Residual,
    SequenceFirst,
    ShrinkingShortcut,
    SkipTower,
    SplitBranch,
    SqueezeExcite,
    SqueezeThenLinear,
    TinyCNN,
    TinyUNet,
    Tokens,
    TwoHeads,
    TwoStages,
    ViewThenLinear,
    Wrapped,
)
from torch import nn
from torchvision.models import (
    convnext_tiny,
    mobilenet_v3_small,
    resnet18,
    resnet50,
    shufflenet_v2_x1_0,
    vgg16,
)
from torchvision.models.segmentation import deeplabv3_resnet50
from torchvision.ops import Permute

from cutaway.group import group
from cutaway.layout import layout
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
        lambda x: torch.transpose(input=x, dim0=1, dim1=3),
        lambda x: torch.movedim(input=x, source=1, destination=-1),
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


def convolution_then(change, channels=16):
    return Wrapped(nn.Conv2d(3, channels, 3, padding=1), change)


@pytest.mark.parametrize(
    ("model", "size", "last_block"),
    [
        (SqueezeThenLinear(), (3, 8, 8), ("linear", 10, ())),
        (ViewThenLinear(), (3, 8, 8), ("linear", 10, ())),
        (convolution_then(lambda x: x.argmax(1)), (3, 32, 48), ("other", 1, (32, 48))),
        (convolution_then(lambda x: x.mean(dim=1)), (3, 32, 48), ("pool", 1, (32, 48))),
        (SequenceFirst(), (3, 20), ("linear", 16, (18,))),
        (Tokens(), (3, 10, 10), ("linear", 16, (64,))),
    ],
    ids=["squeeze", "view-all", "argmax", "mean-over-channels", "sequence-first", "mT"],
)
def test_channels_survive_lost_and_moved_dimensions(model, size, last_block):
    assert channels_and_sizes(diagram(model, size))[-1] == last_block


def shuffled_pixels(x):
    batch, channels, height, width = x.shape
    x = x.view(batch, channels // 4, 2, 2, height, width).permute(0, 1, 4, 2, 5, 3)
    x = x.reshape(batch, channels // 4, height * 2, width * 2)
    return torch.cat([x, x], dim=1)


def shuffled_channels(x):
    batch, channels, height, width = x.shape
    x = x.view(batch, 2, channels // 2, height, width).transpose(1, 2).contiguous()
    x = x.view(batch, -1, height, width)
    return torch.cat([x, x], dim=1)


def split_into_heads(x):
    batch, channels = x.shape[:2]
    tokens = x.flatten(2).transpose(1, 2)
    heads = tokens.view(batch, -1, 4, channels // 4).transpose(1, 2)
    joined = heads.transpose(1, 2).reshape(batch, -1, channels)
    return torch.cat([joined, joined], dim=-1)


def joined_while_split_into_heads(x):
    batch, channels = x.shape[:2]
    heads = x.flatten(2).transpose(1, 2).view(batch, -1, 4, channels // 4).transpose(1, 2)
    return torch.cat([heads, heads], dim=-1)  # 4 heads of 4 features, twice over


@pytest.mark.parametrize(
    ("change", "last_block"),
    [
        (shuffled_pixels, ("concat", 8, (16, 16))),
        (shuffled_channels, ("concat", 32, (8, 8))),
        (split_into_heads, ("concat", 32, (64,))),
        (joined_while_split_into_heads, ("concat", 32, (64,))),
    ],
)
def test_channels_survive_being_split_and_merged(change, last_block):
    assert channels_and_sizes(diagram(convolution_then(change), (3, 8, 8)))[-1] == last_block


@pytest.mark.parametrize("make", [resnet18, shufflenet_v2_x1_0, convnext_tiny, mobilenet_v3_small])
def test_every_layer_block_shows_its_modules_channel_count(make):
    model = make()
    graph = trace(model, (3, 224, 224))
    for block in group(graph, collapse=False).blocks:
        if block.kind in ("conv", "linear"):
            name = next(
                graph.nodes[i].name for i in block.node_ids if graph.nodes[i].kind == block.kind
            )
            module = model.get_submodule(name)
            expected = getattr(module, "out_channels", getattr(module, "out_features", None))
            assert block.channels == expected, name


def test_identical_parallel_branches_are_all_drawn():
    d = diagram(ParallelBranches(), (3, 8, 8))
    assert [link.label for link in d.shortcuts] == ["3×3 conv, 4"] * 3
    heights = {min(y for _, y in arc.points) for arc in layout(d).arcs}
    assert len(heights) == 3


@pytest.mark.parametrize(
    ("make", "size"),
    [
        (resnet18, (3, 224, 224)),
        (TinyUNet, (1, 32, 32)),
        (lambda: deeplabv3_resnet50(weights=None, weights_backbone=None), (3, 224, 224)),
    ],
    ids=["resnet18", "unet", "deeplabv3"],
)
def test_every_merge_shows_all_of_its_inputs(make, size):
    graph = trace(make(), size)
    d = group(graph, collapse=False)
    for index, block in enumerate(d.blocks):
        if block.kind in ("add", "concat"):
            merge = next(
                graph.nodes[i] for i in block.node_ids if graph.nodes[i].kind == block.kind
            )
            drawn = 1 + sum(link.target == index for link in d.shortcuts)
            assert drawn >= len(merge.inputs), (index, block.kind)


@pytest.mark.parametrize(
    ("in_place", "kinds"),
    [
        (False, ["input", "conv", "conv", "concat", "conv"]),
        (True, ["input", "conv", "conv", "add", "conv"]),
    ],
    ids=["assigned", "added-in-place"],
)
def test_a_layer_written_into_a_slice_is_still_drawn(in_place, kinds):
    d = diagram(PartialConv(in_place), (3, 8, 8))
    assert [b.kind for b in d.blocks] == kinds


def test_stage_numbers_stay_in_step_after_collapsing():
    model = nn.Sequential(
        nn.Conv2d(3, 4, 3, padding=1), Hourglass(), Hourglass(), Hourglass(), nn.MaxPool2d(2)
    )
    names = stage_names(diagram(model, (3, 8, 8)))
    assert names == ["stage 1", "stage 2", "stage 3", "stage 4"]


def test_the_main_line_keeps_the_picture_size_through_squeeze_and_excite():
    d = diagram(nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), SqueezeExcite()), (3, 8, 8))
    assert [b.kind for b in d.blocks] == ["input", "conv", "conv", "multiply"]
    (link,) = d.shortcuts
    assert link.label == "pool → 1×1 conv, 2 → 1×1 conv, 8"


@pytest.mark.parametrize("functional", [False, True])
def test_modules_that_differ_only_in_dilation_do_not_collapse(functional):
    blocks = [Dilated(d, functional=functional) for d in (1, 2, 4, 8)]
    d = diagram(nn.Sequential(nn.Conv1d(2, 4, 3, padding=1), *blocks), (2, 64))
    assert {b.repeat for b in d.blocks} == {1}


def test_a_branch_that_splits_is_not_written_as_a_sequence():
    (link,) = diagram(SplitBranch(), (3, 8, 8)).shortcuts
    assert "→" not in link.label and link.label.count("conv") == 3


def test_a_shortcut_that_changes_shape_says_so():
    model = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), ShrinkingShortcut())
    (link,) = diagram(model, (3, 32, 32)).shortcuts
    assert link.label == "16×32×32 → 32×16×16"


def test_a_norm_that_starts_the_next_module_does_not_stop_a_repeat():
    stage = nn.Sequential(AddBack(), AddBack(), AddBack())
    downsample = nn.Sequential(nn.GroupNorm(1, 8), nn.Conv2d(8, 16, 2, stride=2))
    model = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), stage, downsample)
    d = diagram(model, (3, 8, 8))
    assert [(b.kind, b.repeat) for b in d.blocks[2:4]] == [("conv", 3), ("add", 3)]


def test_convnext_stages_collapse_completely():
    d = diagram(convnext_tiny())
    # ConvNeXt-Tiny is built from stages of 3, 3, 9 and 3 blocks.
    assert [b.repeat for b in d.blocks if b.kind == "add"] == [3, 3, 9, 3]


@pytest.mark.parametrize(
    "wrap",
    [lambda model: nn.Sequential(OrderedDict(backbone=model)), nn.DataParallel],
    ids=["inside-a-module", "DataParallel"],
)
def test_a_wrapped_model_keeps_its_stage_names(wrap):
    names = stage_names(diagram(wrap(resnet18())))
    assert names == ["input", "conv1", "layer1", "layer2", "layer3", "layer4", "avgpool", "fc"]


def test_a_module_that_another_stage_also_sits_in_names_neither():
    backbone = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.MaxPool2d(2))
    backbone.add_module("tail", nn.Conv2d(8, 8, 3, padding=1))
    model = nn.Sequential(OrderedDict(backbone=backbone))
    assert stage_names(diagram(model, (3, 8, 8))) == ["stage 1", "tail"]


def test_block_kernel_stride_and_tooltip_on_tinycnn():
    d = diagram(TinyCNN(), (3, 32, 32))
    assert d.blocks[0].tooltip == "input · 3 ch · 32×32"
    conv = d.blocks[1]
    assert conv.kernel == (3, 3)
    assert conv.stride == (1, 1)
    assert conv.tooltip == "conv1 · Conv2d 3×3 · 8 ch · 32×32 (+ BatchNorm2d, ReLU)"
    linear = d.blocks[-1]
    assert linear.kernel == ()
    assert linear.stride == ()
    assert "fc" in linear.tooltip and "Linear" in linear.tooltip and "10 ch" in linear.tooltip


def test_block_stride_and_repeat_tooltip_on_resnet18():
    d = diagram(resnet18())
    stem = d.blocks[1]
    assert stem.kernel == (7, 7)
    assert stem.stride == (2, 2)
    assert stem.tooltip == "conv1 · Conv2d 7×7 s2 · 64 ch · 112×112 (+ BatchNorm2d, ReLU)"
    repeated = [b for b in d.blocks if b.repeat == 2]
    assert repeated
    assert all(b.tooltip.endswith(" (×2)") for b in repeated)
