import itertools

import pytest
from models import Residual, SkipTower, TinyCNN, TinyUNet
from torchvision.models import resnet18

from cutaway.group import Block, Diagram, group
from cutaway.layout import Box, faces, layout
from cutaway.trace import trace

MODELS = [(TinyUNet, (1, 32, 32)), (resnet18, (3, 224, 224)), (SkipTower, (3, 8, 8))]


def scene_of(model, size=(3, 224, 224)):
    return layout(group(trace(model, size)))


def plain_block(channels, size):
    return Block("conv", "Conv2d", channels, size, None, 1, "stage 1", ())


@pytest.mark.parametrize(("make", "size"), MODELS)
def test_boxes_do_not_overlap_and_fit_the_scene(make, size):
    scene = scene_of(make(), size)
    spans = [[x for face in faces(b).values() for x, _ in face] for b in scene.boxes]
    assert all(max(a) < min(b) for a, b in itertools.pairwise(spans))
    points = [p for b in scene.boxes for face in faces(b).values() for p in face]
    points += [p for arc in scene.arcs for p in arc.points]
    assert all(0 <= x <= scene.width and 0 <= y <= scene.height for x, y in points)


def test_size_and_channels_set_box_shape():
    boxes = scene_of(TinyCNN(), (3, 32, 32)).boxes
    first_conv, second_conv = boxes[1], boxes[3]
    assert first_conv.height > second_conv.height  # 32x32 vs 16x16
    assert second_conv.width > first_conv.width  # 16 vs 8 channels


def test_arcs_pass_above_the_boxes_they_span():
    d = group(trace(TinyUNet(), (1, 32, 32)))
    scene = layout(d)
    for arc in scene.arcs:
        top = min(y for _, y in arc.points)  # y grows downward
        spanned = scene.boxes[arc.link.source : arc.link.target + 1]
        assert all(top < y for b in spanned for face in faces(b).values() for _, y in face)


def test_depth_is_drawn_at_45_degrees_and_half_length():
    # Depth 40 is drawn 20 long, so it moves 14.142 right and 14.142 up.
    top = faces(Box(block=0, x=10, y=100, width=20, height=30, depth=40))["top"]
    assert top[0] == (10, 100)
    assert top[1] == pytest.approx((24.142, 85.858), abs=0.001)


def test_very_few_and_very_many_channels_both_stay_visible():
    boxes = layout(Diagram((plain_block(3, (224, 224)), plain_block(2048, (7, 7))), ())).boxes
    few, many = boxes[0].width, boxes[1].width
    assert 8 <= few < many <= 80


def test_shortcuts_that_cross_the_same_blocks_run_at_different_heights():
    scene = scene_of(SkipTower(), (3, 8, 8))
    levels = [min(y for _, y in arc.points) for arc in scene.arcs]
    assert len(set(levels)) == len(levels) == 2


def test_an_add_is_small_and_flat_so_it_can_be_drawn_as_a_circle():
    d = group(trace(Residual(), (3, 16, 16)))
    add = layout(d).boxes[-1]
    assert d.blocks[add.block].kind == "add"
    assert add.depth == 0 and add.width == add.height < 30


def test_stage_names_have_room_to_be_read():
    # Each name is far wider than the single thin box above it.
    names = ["classifier", "regression_head", "segmentation_head"]
    blocks = tuple(Block("linear", "Linear", 4, (), None, 1, name, ()) for name in names)
    scene = layout(Diagram(blocks, ()))
    # At least 6 units per character, centred under its stage, without touching the next.
    spans = [((a + b) / 2, len(name) * 6 / 2) for name, a, b in scene.stages]
    assert all(c1 + h1 < c2 - h2 for (c1, h1), (c2, h2) in itertools.pairwise(spans))
