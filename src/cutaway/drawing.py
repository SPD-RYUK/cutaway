"""Everything the figure is made of: shapes and labels, each at its position.

The SVG, TikZ and PDF writers all draw this list, so all formats always show the same
thing. Coordinates are page coordinates: x grows to the right and y grows downward.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace

from cutaway.graph import Kind
from cutaway.group import Block, Diagram
from cutaway.layout import SKEW, Arc, Box, Point, Scene, faces, kernel_label
from cutaway.style import INK, LINE, OUTLINE, THEMES, Theme, activation_name, shade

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
    color: str = INK


@dataclass(frozen=True)
class Group:
    module: str
    tooltip: str
    shapes: tuple[Shape, ...]


Shape = Polygon | Line | Circle | Label | Group


@dataclass(frozen=True)
class Drawing:
    width: int
    height: int
    shapes: tuple[Shape, ...]  # in painting order


def flatten_shapes(shapes: Sequence[Shape]) -> Iterator[Polygon | Line | Circle | Label]:
    """Yield leaf shapes in painting order, descending into any Group."""
    for shape in shapes:
        if isinstance(shape, Group):
            yield from flatten_shapes(shape.shapes)
        else:
            yield shape


def _module_name(block: Block) -> str:
    if block.unit:
        return block.unit
    if block.kind == "input":
        return "input"
    if block.tooltip:
        first = block.tooltip.split(" · ", 1)[0]
        if first and first != block.label and not first.startswith(f"{block.label} "):
            return first
    return ""


def _arrowhead(tip: Point, *, down: bool, color: str = LINE) -> Polygon:
    x, y = tip
    wings = ((x - 3.5, y - 6), (x + 3.5, y - 6)) if down else ((x - 6, y - 3.5), (x - 6, y + 3.5))
    return Polygon((tip, *wings), color, outline=None)


def _activations(block: Block) -> list[str]:
    return [activation_name(a) for a in block.activation.split(" + ")] if block.activation else []


def _circle(
    kind: Kind,
    cx: float,
    cy: float,
    r: float,
    *,
    theme: Theme,
    activated: bool = False,
) -> Iterator[Shape]:
    """A ring with + for add, × for multiply and two bars for concatenate."""
    yield Circle((cx, cy), r, theme.fill[kind], outline=theme.circle_stroke, width=1.3)
    if activated:  # followed by an activation: a ring of its color inside the outer one
        yield Circle((cx, cy), r - 2.2, theme.fill[kind], outline=theme.fill["act"], width=2.2)
    s = r * 0.55
    if kind == "add":
        strokes = (((cx - s, cy), (cx + s, cy)), ((cx, cy - s), (cx, cy + s)))
    elif kind == "multiply":
        s *= 0.75
        strokes = (((cx - s, cy - s), (cx + s, cy + s)), ((cx - s, cy + s), (cx + s, cy - s)))
    else:
        strokes = (((cx - 2, cy - s), (cx - 2, cy + s)), ((cx + 2, cy - s), (cx + 2, cy + s)))
    for stroke in strokes:
        yield Line(stroke, color=theme.circle_stroke, width=1.3)


def _box(block: Block, box: Box, *, theme: Theme) -> Iterator[Shape]:
    if block.kind in _MERGES:
        center = (box.x + box.width / 2, box.y + box.height / 2)
        activated = block.activation is not None
        yield from _circle(block.kind, *center, box.width / 2, theme=theme, activated=activated)
        return
    fill = theme.fill[block.kind]
    dashed = block.kind == "other"
    sides = faces(box)
    yield Polygon(sides["top"], shade(fill, theme.top_shade), outline=theme.outline, dashed=dashed)
    yield Polygon(
        sides["side"], shade(fill, theme.side_shade), outline=theme.outline, dashed=dashed
    )
    yield Polygon(sides["front"], fill, outline=theme.outline, dashed=dashed)
    if block.activation:
        # A band across the far end of the block, as PlotNeuralNet draws it.
        band = min(max(box.width * 0.3, 3), box.width * 0.5)
        end = faces(replace(box, x=box.x + box.width - band, width=band))
        stripe = theme.fill["act"]
        yield Polygon(
            end["top"], shade(stripe, theme.top_shade), outline=theme.outline, dashed=dashed
        )
        yield Polygon(
            end["side"], shade(stripe, theme.side_shade), outline=theme.outline, dashed=dashed
        )
        yield Polygon(end["front"], stripe, outline=theme.outline, dashed=dashed)


def _connector(a: Box, b: Box, *, theme: Theme) -> Iterator[Shape]:
    """A short arrow along the centre line, from one block to the next."""
    start = (a.x + a.width + a.depth * SKEW / 2, a.y + a.height / 2 - a.depth * SKEW / 2)
    end = (b.x, b.y + b.height / 2 - b.depth * SKEW / 2)
    yield Line((start, end), color=theme.line)
    yield _arrowhead(end, down=False, color=theme.line)


def _arc(arc: Arc, *, theme: Theme) -> Iterator[Shape]:
    start, (x1, top), (x2, _), end = arc.points
    yield Circle(start, 2.4, theme.line)  # where it branches off
    yield Line(arc.points, color=theme.line, corner=4)
    yield _arrowhead(end, down=True, color=theme.line)
    if arc.link.label:
        yield Label(((x1 + x2) / 2, top - 4), arc.link.label, size=10.5, color=theme.ink)


def _size_labels(diagram: Diagram, boxes: Sequence[Box], *, theme: Theme) -> Iterator[Label]:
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
        yield Label(at, text, size=10.5, angle=45, color=theme.ink)


def _repeat_groups(
    diagram: Diagram,
    boxes: Sequence[Box],
    *,
    show_kernels: bool = False,
) -> Iterator[tuple[float, float, float, int]]:
    """(left, right, height of the bracket, repeat) for each run of blocks that repeats."""
    groups = itertools.groupby(boxes, key=lambda b: diagram.blocks[b.block].unit)
    for unit, members in groups:
        run = list(members)
        repeat = diagram.blocks[run[0].block].repeat
        if unit and repeat > 1:
            right = run[-1].x + run[-1].width + run[-1].depth * SKEW
            height = max(_bracket_line(diagram, b, show_kernels=show_kernels) for b in run)
            yield run[0].x, right, height, repeat


def _bracket_line(diagram: Diagram, box: Box, *, show_kernels: bool = False) -> float:
    """Where a bracket under this box can go: clear of the lines of text written there."""
    lines = len(_under(diagram.blocks[box.block], show_kernels=show_kernels))
    return box.y + box.height + max(34, 14 + 12 * lines)


def _under(block: Block, *, show_kernels: bool = False) -> list[str]:
    """The lines written under a block."""
    lines = [] if block.kind in ("add", "multiply") else [str(block.channels)]  # unchanged
    if show_kernels and (klabel := kernel_label(block)):
        lines.append(klabel)
    if block.kind == "other":
        lines.append(block.label)
    activations = _activations(block)
    if len(activations) > 1:  # one band can't say which, so write them
        lines.append(" + ".join(activations))
    return lines


def _stage_line(
    diagram: Diagram,
    boxes: Sequence[Box],
    *,
    show_kernels: bool = False,
) -> float:
    """Where the stage names go: just under the lowest label or bracket."""
    labels = [
        b.y
        + b.height
        + 2
        + 12 * max(1, len(_under(diagram.blocks[b.block], show_kernels=show_kernels)))
        for b in boxes
    ]
    brackets = [y + 13 for _, _, y, _ in _repeat_groups(diagram, boxes, show_kernels=show_kernels)]
    return max(labels + brackets) + 26


def _labels(
    diagram: Diagram,
    scene: Scene,
    *,
    theme: Theme,
    show_kernels: bool = False,
) -> Iterator[Shape]:
    boxes = scene.boxes
    for box in boxes:
        block = diagram.blocks[box.block]
        middle = box.x + box.width / 2
        for line, content in enumerate(_under(block, show_kernels=show_kernels)):
            size = 11 if line == 0 and block.kind not in ("add", "multiply") else 10
            yield Label(
                (middle, box.y + box.height + 14 + 12 * line),
                content,
                size=size,
                color=theme.ink,
            )
    yield from _size_labels(diagram, boxes, theme=theme)
    for left, right, y, repeat in _repeat_groups(diagram, boxes, show_kernels=show_kernels):
        yield Line(((left, y - 5), (left, y), (right, y), (right, y - 5)), color=theme.ink)
        yield Label(((left + right) / 2, y + 13), f"×{repeat}", size=12, bold=True, color=theme.ink)
    line = _stage_line(diagram, boxes, show_kernels=show_kernels)
    for name, start, end in scene.stages:
        yield Label(((start + end) / 2, line), name, size=13, bold=True, color=theme.ink)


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


def _legend(
    entries: list[tuple[Kind, str]],
    x: float,
    y: float,
    *,
    theme: Theme,
) -> Iterator[Shape]:
    for kind, name in entries:
        if kind in _MERGES:
            yield from _circle(kind, x + 6, y, 6, theme=theme)
        else:
            corners = ((x, y - 6), (x + 12, y - 6), (x + 12, y + 6), (x, y + 6))
            yield Polygon(corners, theme.fill[kind], outline=theme.outline, dashed=kind == "other")
        yield Label((x + 18, y + 4), name, centered=False, color=theme.ink)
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


def compose(
    diagram: Diagram,
    scene: Scene,
    *,
    title: str | None = None,
    theme: Theme = THEMES["light"],
    transparent: bool = False,
    show_kernels: bool = False,
) -> Drawing:
    """Place every shape and label of the figure, including the title and the legend."""
    entries = _legend_entries(diagram)
    needed = max(_legend_width(entries), len(title or "") * _CHARACTER * 1.5) + 40
    width = math.ceil(max(scene.width, needed))
    # Centre the diagram, and leave room for the title above it.
    scene = _moved(scene, (width - scene.width) / 2, _TITLE_SPACE if title else 0)
    height = math.ceil(
        _stage_line(diagram, scene.boxes, show_kernels=show_kernels) + _LEGEND_SPACE + 6
    )

    page = ((0, 0), (width, 0), (width, height), (0, height))
    shapes: list[Shape] = [] if transparent else [Polygon(page, theme.background, outline=None)]
    for a, b in itertools.pairwise(scene.boxes):
        shapes += _connector(a, b, theme=theme)
    for box in scene.boxes:
        block = diagram.blocks[box.block]
        shapes.append(
            Group(
                module=_module_name(block),
                tooltip=block.tooltip,
                shapes=tuple(_box(block, box, theme=theme)),
            )
        )
    for arc in scene.arcs:
        shapes += _arc(arc, theme=theme)
    shapes += _labels(diagram, scene, theme=theme, show_kernels=show_kernels)
    if title:
        shapes.append(Label((width / 2, 24), title, size=16, bold=True, color=theme.ink))
    legend_x = (width - _legend_width(entries)) / 2
    legend_y = height - _LEGEND_SPACE / 2
    shapes += _legend(entries, legend_x, legend_y, theme=theme)
    return Drawing(width, height, tuple(shapes))
