"""Everything the figure is made of: shapes and labels, each at its position.

The SVG and TikZ writers both draw this list, so the two formats always show the same
thing. Coordinates are page coordinates: x grows to the right and y grows downward.
"""

import itertools
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace

from cutaway.graph import Kind
from cutaway.group import Block, Diagram
from cutaway.layout import SKEW, Arc, Box, Point, Scene, faces
from cutaway.style import FILL, INK, LINE, OUTLINE, activation_name, shade

_MERGES = ("add", "concat", "multiply")  # drawn as circles

_LEGEND_NAMES = {
    "conv": "convolution",
    "deconv": "transposed convolution",
    "pool": "pooling",
    "linear": "fully connected",
    "upsample": "upsampling",
    "act": "activation",
    "norm": "normalization",
    "dropout": "dropout",
    "reshape": "reshape",
    "other": "other layer",
    "add": "add",
    "concat": "concatenate",
    "multiply": "multiply",
}

_TITLE_SPACE = 34
_LEGEND_SPACE = 36
_CHARACTER = 6.4  # width to allow for one character of legend or title text


@dataclass(frozen=True)
class Polygon:
    points: tuple[Point, ...]
    fill: str
    outline: str | None = OUTLINE
    dashed: bool = False


@dataclass(frozen=True)
class Line:
    points: tuple[Point, ...]
    color: str = LINE
    width: float = 1.2
    corner: float = 0  # the radius that bends are rounded to


@dataclass(frozen=True)
class Circle:
    center: Point
    radius: float
    fill: str
    outline: str | None = None
    width: float = 0  # of the outline


@dataclass(frozen=True)
class Label:
    at: Point  # on the baseline
    content: str
    size: float = 11
    centered: bool = True  # otherwise the text starts at the point
    bold: bool = False
    angle: float = 0  # degrees, anticlockwise


Shape = Polygon | Line | Circle | Label


@dataclass(frozen=True)
class Drawing:
    width: int
    height: int
    shapes: tuple[Shape, ...]  # in painting order


def _arrowhead(tip: Point, *, down: bool) -> Polygon:
    x, y = tip
    wings = ((x - 3.5, y - 6), (x + 3.5, y - 6)) if down else ((x - 6, y - 3.5), (x - 6, y + 3.5))
    return Polygon((tip, *wings), LINE, outline=None)


def _activations(block: Block) -> list[str]:
    return [activation_name(a) for a in block.activation.split(" + ")] if block.activation else []


def _circle(
    kind: Kind, cx: float, cy: float, r: float, *, activated: bool = False
) -> Iterator[Shape]:
    """A white ring with + for add, × for multiply and two bars for concatenate."""
    yield Circle((cx, cy), r, FILL[kind], outline="#000000", width=1.3)
    if activated:  # followed by an activation: a ring of its color inside the black one
        yield Circle((cx, cy), r - 2.2, FILL[kind], outline=FILL["act"], width=2.2)
    s = r * 0.55
    if kind == "add":
        strokes = (((cx - s, cy), (cx + s, cy)), ((cx, cy - s), (cx, cy + s)))
    elif kind == "multiply":
        s *= 0.75
        strokes = (((cx - s, cy - s), (cx + s, cy + s)), ((cx - s, cy + s), (cx + s, cy - s)))
    else:
        strokes = (((cx - 2, cy - s), (cx - 2, cy + s)), ((cx + 2, cy - s), (cx + 2, cy + s)))
    for stroke in strokes:
        yield Line(stroke, color="#000000", width=1.3)


def _box(block: Block, box: Box) -> Iterator[Shape]:
    if block.kind in _MERGES:
        center = (box.x + box.width / 2, box.y + box.height / 2)
        activated = block.activation is not None
        yield from _circle(block.kind, *center, box.width / 2, activated=activated)
        return
    fill = FILL[block.kind]
    dashed = block.kind == "other"
    sides = faces(box)
    yield Polygon(sides["top"], shade(fill, 0.35), dashed=dashed)
    yield Polygon(sides["side"], shade(fill, -0.18), dashed=dashed)
    yield Polygon(sides["front"], fill, dashed=dashed)
    if block.activation:
        # A band across the far end of the block, as PlotNeuralNet draws it.
        band = min(max(box.width * 0.3, 3), box.width * 0.5)
        end = faces(replace(box, x=box.x + box.width - band, width=band))
        stripe = FILL["act"]
        yield Polygon(end["top"], shade(stripe, 0.35), dashed=dashed)
        yield Polygon(end["side"], shade(stripe, -0.18), dashed=dashed)
        yield Polygon(end["front"], stripe, dashed=dashed)


def _connector(a: Box, b: Box) -> Iterator[Shape]:
    """A short arrow along the centre line, from one block to the next."""
    start = (a.x + a.width + a.depth * SKEW / 2, a.y + a.height / 2 - a.depth * SKEW / 2)
    end = (b.x, b.y + b.height / 2 - b.depth * SKEW / 2)
    yield Line((start, end))
    yield _arrowhead(end, down=False)


def _arc(arc: Arc) -> Iterator[Shape]:
    start, (x1, top), (x2, _), end = arc.points
    yield Circle(start, 2.4, LINE)  # where it branches off
    yield Line(arc.points, corner=4)
    yield _arrowhead(end, down=True)
    if arc.link.label:
        yield Label(((x1 + x2) / 2, top - 4), arc.link.label, size=10.5)


def _size_labels(diagram: Diagram, boxes: Sequence[Box]) -> Iterator[Label]:
    """The image size, once per stage, along the depth edge of its last solid block."""
    stages = itertools.groupby(boxes, key=lambda b: diagram.blocks[b.block].stage)
    for _, members in stages:
        solid = [b for b in members if b.depth and diagram.blocks[b.block].size]
        if not solid:
            continue
        box = solid[-1]
        size = diagram.blocks[box.block].size
        square = len(size) == 2 and size[0] == size[1]
        text = str(size[0]) if square else "×".join(map(str, size))
        d = box.depth * SKEW
        # The middle of the lower right edge, pushed out at right angles to it.
        out = 11 * math.sqrt(0.5)
        at = (box.x + box.width + d / 2 + out, box.y + box.height - d / 2 + out)
        yield Label(at, text, size=10.5, angle=45)


def _repeat_groups(
    diagram: Diagram, boxes: Sequence[Box]
) -> Iterator[tuple[float, float, float, int]]:
    """(left, right, height of the bracket, repeat) for each run of blocks that repeats."""
    groups = itertools.groupby(boxes, key=lambda b: diagram.blocks[b.block].unit)
    for unit, members in groups:
        run = list(members)
        repeat = diagram.blocks[run[0].block].repeat
        if unit and repeat > 1:
            right = run[-1].x + run[-1].width + run[-1].depth * SKEW
            yield run[0].x, right, max(_bracket_line(diagram, b) for b in run), repeat


def _bracket_line(diagram: Diagram, box: Box) -> float:
    """Where a bracket under this box can go: clear of the lines of text written there."""
    lines = len(_under(diagram.blocks[box.block]))
    return box.y + box.height + max(34, 14 + 12 * lines)


def _under(block: Block) -> list[str]:
    """The lines written under a block."""
    lines = [] if block.kind in ("add", "multiply") else [str(block.channels)]  # unchanged
    if block.kind == "other":
        lines.append(block.label)
    activations = _activations(block)
    if len(activations) > 1:  # one band can't say which, so write them
        lines.append(" + ".join(activations))
    return lines


def _stage_line(diagram: Diagram, boxes: Sequence[Box]) -> float:
    """Where the stage names go: just under the lowest label or bracket."""
    labels = [b.y + b.height + 2 + 12 * max(1, len(_under(diagram.blocks[b.block]))) for b in boxes]
    brackets = [y + 13 for _, _, y, _ in _repeat_groups(diagram, boxes)]
    return max(labels + brackets) + 26


def _labels(diagram: Diagram, scene: Scene) -> Iterator[Shape]:
    boxes = scene.boxes
    for box in boxes:
        middle = box.x + box.width / 2
        for line, content in enumerate(_under(diagram.blocks[box.block])):
            size = 11 if content.isdigit() else 10
            yield Label((middle, box.y + box.height + 14 + 12 * line), content, size=size)
    yield from _size_labels(diagram, boxes)
    for left, right, y, repeat in _repeat_groups(diagram, boxes):
        yield Line(((left, y - 5), (left, y), (right, y), (right, y - 5)), color=INK)
        yield Label(((left + right) / 2, y + 13), f"×{repeat}", size=12, bold=True)
    line = _stage_line(diagram, boxes)
    for name, start, end in scene.stages:
        yield Label(((start + end) / 2, line), name, size=13, bold=True)


def _legend_entries(diagram: Diagram) -> list[tuple[Kind, str]]:
    """(kind, name) for each color or symbol in the figure, in order of appearance."""
    entries: dict[tuple[Kind, str], None] = dict.fromkeys(
        (block.kind, _LEGEND_NAMES[block.kind]) for block in diagram.blocks if block.kind != "input"
    )
    activations = dict.fromkeys(a for b in diagram.blocks for a in _activations(b))
    if activations:
        entries[("act", " / ".join(activations))] = None
    return list(entries)


def _legend_width(entries: list[tuple[Kind, str]]) -> float:
    return sum(18 + len(name) * _CHARACTER + 20 for _, name in entries) - 20


def _legend(entries: list[tuple[Kind, str]], x: float, y: float) -> Iterator[Shape]:
    for kind, name in entries:
        if kind in _MERGES:
            yield from _circle(kind, x + 6, y, 6)
        else:
            corners = ((x, y - 6), (x + 12, y - 6), (x + 12, y + 6), (x, y + 6))
            yield Polygon(corners, FILL[kind], dashed=kind == "other")
        yield Label((x + 18, y + 4), name, centered=False)
        x += 18 + len(name) * _CHARACTER + 20


def _moved(scene: Scene, dx: float, dy: float) -> Scene:
    return replace(
        scene,
        boxes=tuple(replace(b, x=b.x + dx, y=b.y + dy) for b in scene.boxes),
        arcs=tuple(
            replace(a, points=tuple((x + dx, y + dy) for x, y in a.points)) for a in scene.arcs
        ),
        stages=tuple((name, a + dx, b + dx) for name, a, b in scene.stages),
    )


def compose(diagram: Diagram, scene: Scene, *, title: str | None = None) -> Drawing:
    """Place every shape and label of the figure, including the title and the legend."""
    entries = _legend_entries(diagram)
    needed = max(_legend_width(entries), len(title or "") * _CHARACTER * 1.5) + 40
    width = math.ceil(max(scene.width, needed))
    # Centre the diagram, and leave room for the title above it.
    scene = _moved(scene, (width - scene.width) / 2, _TITLE_SPACE if title else 0)
    height = math.ceil(_stage_line(diagram, scene.boxes) + _LEGEND_SPACE + 6)

    page = ((0, 0), (width, 0), (width, height), (0, height))
    shapes: list[Shape] = [Polygon(page, "#ffffff", outline=None)]
    for a, b in itertools.pairwise(scene.boxes):
        shapes += _connector(a, b)
    for box in scene.boxes:
        shapes += _box(diagram.blocks[box.block], box)
    for arc in scene.arcs:
        shapes += _arc(arc)
    shapes += _labels(diagram, scene)
    if title:
        shapes.append(Label((width / 2, 24), title, size=16, bold=True))
    shapes += _legend(entries, (width - _legend_width(entries)) / 2, height - _LEGEND_SPACE / 2)
    return Drawing(width, height, tuple(shapes))
