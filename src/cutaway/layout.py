"""Decide where every block goes on the page and how big it is.

A block is drawn as a box in cabinet projection: the front face is a plain rectangle,
and depth goes up and to the right at 45 degrees, drawn at half its length. Sizes are
on a log scale, so 3 channels and 2048 channels both stay visible on the same page.

Page coordinates: x grows to the right and y grows downward, as in SVG.
"""

import itertools
import math
from dataclasses import dataclass, replace

from cutaway.group import Block, Diagram, Link

# How far one unit of depth moves a point right, and up.
SKEW = 0.5 * math.cos(math.radians(45))

# Each size is (smallest, added per doubling, largest).
_EXTENT = (14, 13, 150)  # height and depth, from the spatial size
_WIDTH = (6, 3.5, 56)  # width, from the number of channels
_CIRCLE = 16  # add, concat and multiply only merge paths, so they are small circles

_MARGIN = 30
_LABEL_SPACE = 70  # under the boxes, for channel counts, repeat brackets and stage names
_GAP = 14
_STAGE_GAP = 30
_CHARACTER = 7  # room to allow per character of a stage name
_LABEL_CHARACTER = 6  # and per character of a shortcut label, which is smaller
_ARC_CLEARANCE = 18  # between a shortcut and the tallest box under it
_ARC_STEP = 22  # between stacked shortcuts, enough for a label

Point = tuple[float, float]


@dataclass(frozen=True)
class Box:
    block: int  # index into Diagram.blocks
    x: float  # front face, top-left corner
    y: float
    width: float  # grows with channels
    height: float  # grows with spatial size
    depth: float  # drawn at 45 degrees, half length


@dataclass(frozen=True)
class Arc:
    link: Link
    points: tuple[Point, ...]  # up from the source, across, down to the target


@dataclass(frozen=True)
class Scene:
    boxes: tuple[Box, ...]
    arcs: tuple[Arc, ...]
    stages: tuple[tuple[str, float, float], ...]  # name, x start, x end
    width: float
    height: float


def faces(box: Box) -> dict[str, tuple[Point, ...]]:
    """The corners of the three faces of a box that can be seen."""
    x, y, w, h = box.x, box.y, box.width, box.height
    d = box.depth * SKEW
    return {
        "top": ((x, y), (x + d, y - d), (x + w + d, y - d), (x + w, y)),
        "side": ((x + w, y), (x + w + d, y - d), (x + w + d, y + h - d), (x + w, y + h)),
        "front": ((x, y), (x + w, y), (x + w, y + h), (x, y + h)),
    }


def _scale(n: int, smallest: float, per_doubling: float, largest: float) -> float:
    return min(smallest + per_doubling * math.log2(max(n, 1)), largest)


def _size(block: Block) -> tuple[float, float, float]:
    """Width, height and depth of a block's box."""
    if block.kind in ("add", "concat", "multiply"):
        return _CIRCLE, _CIRCLE, 0
    if len(block.size) >= 2:
        tall, deep = block.size[-2], block.size[-1]
    else:  # a sequence has one spatial size, a vector has none
        tall, deep = (block.size[0] if block.size else 1), 1
    return _scale(block.channels, *_WIDTH), _scale(tall, *_EXTENT), _scale(deep, *_EXTENT)


def kernel_label(block: Block) -> str:
    """Short kernel and stride label for conv/deconv blocks, e.g. '3×3 /2'."""
    if block.kind not in ("conv", "deconv") or not block.kernel:
        return ""
    k = "×".join(map(str, block.kernel))
    if block.stride and any(s != 1 for s in block.stride):
        s = (
            str(block.stride[0])
            if len(set(block.stride)) == 1
            else "×".join(map(str, block.stride))
        )
        return f"{k} /{s}"
    return k


def _label_width(block: Block, *, show_kernels: bool = False) -> float:
    """Room for text under a block that may be wider than the box: a type, or activations."""
    lines = [block.label] if block.kind == "other" else []
    if show_kernels and (klabel := kernel_label(block)):
        lines.append(klabel)
    if block.activation and " + " in block.activation:
        lines.append(block.activation)
    return max(map(len, lines), default=0) * _CHARACTER


def _top(box: Box, side: int) -> Point:
    """The middle of a box's top face, nudged right (side=1) or left (side=-1).

    The nudge keeps a shortcut leaving a box apart from one arriving at it.
    """
    d = box.depth * SKEW
    return box.x + (box.width + d) / 2 + side * min(box.width / 4, 4), box.y - d / 2


def _reach(link: Link, start: float, end: float) -> tuple[float, float]:
    """How far left and right a shortcut and its label go."""
    middle, half = (start + end) / 2, len(link.label) * _LABEL_CHARACTER / 2
    return min(start, middle - half), max(end, middle + half)


def _arcs(links: tuple[Link, ...], boxes: list[Box]) -> list[Arc]:
    """Route each shortcut above the boxes it passes, and above what it would run into."""
    arcs: list[Arc] = []
    placed: list[tuple[Link, float, float, float]] = []  # (link, height, left, right)
    # Short ones first, so that longer ones go over them.
    for link in sorted(links, key=lambda x: (x.target - x.source, x.source)):
        start, end = _top(boxes[link.source], 1), _top(boxes[link.target], -1)
        left, right = _reach(link, start[0], end[0])
        spanned = boxes[link.source : link.target + 1]
        level = min(box.y - box.depth * SKEW for box in spanned) - _ARC_CLEARANCE
        for other, height, other_left, other_right in placed:
            crosses = other.source < link.target and link.source < other.target
            labels_meet = left < other_right + 6 and other_left < right + 6
            if crosses or labels_meet:
                level = min(level, height - _ARC_STEP)
        placed.append((link, level, left, right))
        arcs.append(Arc(link, (start, (start[0], level), (end[0], level), end)))
    return arcs


def layout(diagram: Diagram, *, show_kernels: bool = False) -> Scene:
    """Place the blocks left to right, centred on one line, with shortcuts above."""
    boxes: list[Box] = []
    stages: list[tuple[str, float, float]] = []
    x = _MARGIN
    runs = itertools.groupby(enumerate(diagram.blocks), key=lambda item: item[1].stage)
    for number, (name, run) in enumerate(runs):
        members = []  # (block index, box size, extra room on each side)
        for index, block in run:
            size = _size(block)
            label_w = _label_width(block, show_kernels=show_kernels)
            extra = max(0, (label_w - size[0] - size[2] * SKEW - _GAP) / 2)
            members.append((index, size, extra))
        span = sum(w + d * SKEW + 2 * extra for _, (w, _, d), extra in members)
        span += _GAP * (len(members) - 1)
        padding = max(0, (len(name) * _CHARACTER - span) / 2)  # a long name needs more room
        x += padding + (_STAGE_GAP if number else 0)
        start = x
        for position, (index, (width, height, depth), extra) in enumerate(members):
            x += (_GAP if position else 0) + extra
            # Centre the whole box, depth included, on the line y = 0.
            y = -height / 2 + depth * SKEW / 2
            boxes.append(Box(index, x, y, width, height, depth))
            x += width + depth * SKEW + extra
        stages.append((name, start, x))
        x += padding
    arcs = _arcs(diagram.shortcuts, boxes)

    # Move everything down so that the highest point sits one margin below the top, and
    # right if a shortcut's label would hang off the left edge.
    ys = [y for box in boxes for face in faces(box).values() for _, y in face]
    ys += [y for arc in arcs for _, y in arc.points]
    reaches = [_reach(arc.link, arc.points[0][0], arc.points[-1][0]) for arc in arcs]
    right = max([x, *(high for _, high in reaches)])
    dx = max(0, _MARGIN - min([_MARGIN, *(low for low, _ in reaches)]))
    dy = _MARGIN - min(ys)
    boxes = [replace(box, x=box.x + dx, y=box.y + dy) for box in boxes]
    arcs = [replace(arc, points=tuple((px + dx, py + dy) for px, py in arc.points)) for arc in arcs]
    stages = [(name, start + dx, end + dx) for name, start, end in stages]
    label_space = _LABEL_SPACE + (12 if show_kernels else 0)
    height = max(ys) + dy + label_space
    return Scene(tuple(boxes), tuple(arcs), tuple(stages), right + dx + _MARGIN, height)
