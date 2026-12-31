"""Draw a laid-out diagram as SVG."""

import itertools
import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import replace
from xml.sax.saxutils import escape

from cutaway.graph import Kind
from cutaway.group import Block, Diagram
from cutaway.layout import SKEW, Arc, Box, Point, Scene, faces
from cutaway.style import FILL, FONT, INK, LINE, OUTLINE, activation_name, shade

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


def _points(points: Iterable[Point]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in points)


def _polygon(points: Iterable[Point], fill: str, *, dashed: bool = False) -> str:
    dash = ' stroke-dasharray="3 2"' if dashed else ""
    return (
        f'<polygon points="{_points(points)}" fill="{fill}" stroke="{OUTLINE}" '
        f'stroke-width="0.8" stroke-linejoin="round"{dash}/>'
    )


def _path(commands: str, *, color: str = LINE, width: float = 1.2) -> str:
    return f'<path d="{commands}" fill="none" stroke="{color}" stroke-width="{width}"/>'


def _arrowhead(tip: Point, *, down: bool) -> str:
    x, y = tip
    wings = ((x - 3.5, y - 6), (x + 3.5, y - 6)) if down else ((x - 6, y - 3.5), (x - 6, y + 3.5))
    return f'<polygon points="{_points((tip, *wings))}" fill="{LINE}"/>'


def _text(
    x: float,
    y: float,
    content: str,
    *,
    size: float = 11,
    anchor: str = "middle",
    bold: bool = False,
    angle: float = 0,
) -> str:
    extra = ' font-weight="bold"' if bold else ""
    if angle:
        extra += f' transform="rotate({angle} {x:.1f} {y:.1f})"'
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" '
        f'fill="{INK}"{extra}>{escape(content)}</text>'
    )


def _circle(kind: str, cx: float, cy: float, r: float) -> Iterator[str]:
    """A white ring with + for add, × for multiply and two bars for concatenate."""
    yield (
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{FILL["add"]}" '
        f'stroke="#000000" stroke-width="1.3"/>'
    )
    s = r * 0.55
    if kind == "add":
        marks = f"M{cx - s},{cy} H{cx + s} M{cx},{cy - s} V{cy + s}"
    elif kind == "multiply":
        s *= 0.75
        marks = f"M{cx - s},{cy - s} L{cx + s},{cy + s} M{cx - s},{cy + s} L{cx + s},{cy - s}"
    else:
        marks = f"M{cx - 2},{cy - s} V{cy + s} M{cx + 2},{cy - s} V{cy + s}"
    yield _path(marks, color="#000000", width=1.3)


def _box(block: Block, box: Box) -> Iterator[str]:
    if block.kind in _MERGES:
        yield from _circle(block.kind, box.x + box.width / 2, box.y + box.height / 2, box.width / 2)
        return
    fill = FILL[block.kind]
    dashed = block.kind == "other"
    sides = faces(box)
    yield _polygon(sides["top"], shade(fill, 0.35), dashed=dashed)
    yield _polygon(sides["side"], shade(fill, -0.18), dashed=dashed)
    yield _polygon(sides["front"], fill, dashed=dashed)
    if block.activation:
        # A band across the far end of the block, as PlotNeuralNet draws it.
        band = min(max(box.width * 0.3, 3), box.width * 0.5)
        end = faces(replace(box, x=box.x + box.width - band, width=band))
        stripe = FILL["act"]
        yield _polygon(end["top"], shade(stripe, 0.35), dashed=dashed)
        yield _polygon(end["side"], shade(stripe, -0.18), dashed=dashed)
        yield _polygon(end["front"], stripe, dashed=dashed)


def _connector(a: Box, b: Box) -> Iterator[str]:
    """A short arrow along the centre line, from one block to the next."""
    start = (a.x + a.width + a.depth * SKEW / 2, a.y + a.height / 2 - a.depth * SKEW / 2)
    end = (b.x, b.y + b.height / 2 - b.depth * SKEW / 2)
    yield _path(f"M{start[0]:.1f},{start[1]:.1f} L{end[0]:.1f},{end[1]:.1f}")
    yield _arrowhead(end, down=False)


def _arc(arc: Arc) -> Iterator[str]:
    (x0, y0), (x1, top), (x2, _), (x3, y3) = arc.points
    r = 4  # corner radius
    yield f'<circle cx="{x0:.1f}" cy="{y0:.1f}" r="2.4" fill="{LINE}"/>'  # where it branches
    yield _path(
        f"M{x0:.1f},{y0:.1f} V{top + r:.1f} Q{x1:.1f},{top:.1f} {x1 + r:.1f},{top:.1f} "
        f"H{x2 - r:.1f} Q{x2:.1f},{top:.1f} {x2:.1f},{top + r:.1f} V{y3:.1f}"
    )
    yield _arrowhead((x3, y3), down=True)
    if arc.link.label:
        yield _text((x1 + x2) / 2, top - 4, arc.link.label, size=10.5)


def _size_labels(diagram: Diagram, boxes: Sequence[Box]) -> Iterator[str]:
    """The image size, once per stage, along the depth edge of its last solid block."""
    stages = itertools.groupby(boxes, key=lambda b: diagram.blocks[b.block].stage)
    for _, members in stages:
        solid = [b for b in members if b.depth and diagram.blocks[b.block].size]
        if not solid:
            continue
        box = solid[-1]
        size = diagram.blocks[box.block].size
        square = len(size) == 2 and size[0] == size[1]
        label = str(size[0]) if square else "×".join(map(str, size))
        d = box.depth * SKEW
        # The middle of the lower right edge, pushed out at right angles to it.
        out = 11 * math.sqrt(0.5)
        x = box.x + box.width + d / 2 + out
        y = box.y + box.height - d / 2 + out
        yield _text(x, y, label, size=10.5, angle=-45)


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
            yield run[0].x, right, max(b.y + b.height for b in run) + 34, repeat


def _stage_line(diagram: Diagram, boxes: Sequence[Box]) -> float:
    """Where the stage names go: just under the lowest label or bracket."""
    labels = [
        b.y + b.height + (26 if diagram.blocks[b.block].kind == "other" else 14) for b in boxes
    ]
    brackets = [y + 13 for _, _, y, _ in _repeat_groups(diagram, boxes)]
    return max(labels + brackets) + 26


def _labels(diagram: Diagram, scene: Scene) -> Iterator[str]:
    boxes = scene.boxes
    for box in boxes:
        block = diagram.blocks[box.block]
        under = box.y + box.height + 14
        middle = box.x + box.width / 2
        if block.kind not in ("add", "multiply"):  # they keep the channel count
            yield _text(middle, under, str(block.channels))
        if block.kind == "other":
            yield _text(middle, under + 12, block.label, size=10)
    yield from _size_labels(diagram, boxes)
    for left, right, y, repeat in _repeat_groups(diagram, boxes):
        yield _path(f"M{left:.1f},{y - 5:.1f} V{y:.1f} H{right:.1f} V{y - 5:.1f}", color=INK)
        yield _text((left + right) / 2, y + 13, f"×{repeat}", size=12, bold=True)
    line = _stage_line(diagram, boxes)
    for name, start, end in scene.stages:
        yield _text((start + end) / 2, line, name, size=13, bold=True)


def _legend_entries(diagram: Diagram) -> list[tuple[Kind, str]]:
    """(kind, name) for each color or symbol in the figure, in order of appearance."""
    entries: dict[tuple[Kind, str], None] = dict.fromkeys(
        (block.kind, _LEGEND_NAMES[block.kind]) for block in diagram.blocks if block.kind != "input"
    )
    activations = dict.fromkeys(
        activation_name(b.activation) for b in diagram.blocks if b.activation
    )
    if activations:
        entries[("act", " / ".join(activations))] = None
    return list(entries)


def _legend_width(entries: list[tuple[Kind, str]]) -> float:
    return sum(18 + len(name) * _CHARACTER + 20 for _, name in entries) - 20


def _legend(entries: list[tuple[Kind, str]], x: float, y: float) -> Iterator[str]:
    for kind, name in entries:
        if kind in _MERGES:
            yield from _circle(kind, x + 6, y, 6)
        else:
            corners = ((x, y - 6), (x + 12, y - 6), (x + 12, y + 6), (x, y + 6))
            yield _polygon(corners, FILL[kind], dashed=kind == "other")
        yield _text(x + 18, y + 4, name, anchor="start")
        x += 18 + len(name) * _CHARACTER + 20


def render_svg(diagram: Diagram, scene: Scene, *, title: str | None = None) -> str:
    """The whole figure as one SVG document."""
    entries = _legend_entries(diagram)
    needed = max(_legend_width(entries), len(title or "") * _CHARACTER * 1.5) + 40
    width = math.ceil(max(scene.width, needed))
    top = _TITLE_SPACE if title else 0

    # Centre the diagram, and leave room for the title above it.
    left = (width - scene.width) / 2
    scene = replace(
        scene,
        boxes=tuple(replace(b, x=b.x + left, y=b.y + top) for b in scene.boxes),
        arcs=tuple(
            replace(a, points=tuple((x + left, y + top) for x, y in a.points)) for a in scene.arcs
        ),
        stages=tuple((name, a + left, b + left) for name, a, b in scene.stages),
    )
    height = math.ceil(_stage_line(diagram, scene.boxes) + _LEGEND_SPACE + 6)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="{escape(FONT)}" '
        'style="max-width: 100%; height: auto">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
    ]
    for a, b in itertools.pairwise(scene.boxes):
        parts += _connector(a, b)
    for box in scene.boxes:
        parts += _box(diagram.blocks[box.block], box)
    for arc in scene.arcs:
        parts += _arc(arc)
    parts += _labels(diagram, scene)
    if title:
        parts.append(_text(width / 2, 24, title, size=16, bold=True))
    parts += _legend(entries, (width - _legend_width(entries)) / 2, height - _LEGEND_SPACE / 2)
    parts.append("</svg>")
    return "\n".join(parts)
