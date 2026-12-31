"""Make the demo video and GIF in gallery/media/, using cutaway's own drawing code.

    uv run python gallery/demo.py

Needs ffmpeg on your PATH and torchvision for the real networks.

The video has three parts: a small network's forward() drawn line by line, a pan across
ResNet-18 and three more networks, and the one line of code that makes a figure.
"""

import subprocess
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from xml.sax.saxutils import escape

import resvg_py
import torch
from torch import nn
from torch.nn.functional import relu
from torchvision.models import resnet18, resnet50, vgg16
from unet import UNet

from cutaway.drawing import Circle, Label, Line, Polygon, Shape, compose
from cutaway.graph import Kind
from cutaway.group import group
from cutaway.layout import layout
from cutaway.style import FILL, FONT, INK, shade
from cutaway.svg import element
from cutaway.trace import trace

WIDTH, HEIGHT, FPS = 1280, 720, 24
MONO = "Menlo, 'DejaVu Sans Mono', 'Liberation Mono', monospace"
_CHARACTER = 12.04  # width of one monospaced character at 20px


class DemoNet(nn.Module):
    """Small enough to show on screen, with both kinds of shortcut."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, padding=1)
        self.down = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.body = nn.Conv2d(64, 64, 3, padding=1)
        self.up = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.head = nn.Conv2d(64, 10, 1)

    def forward(self, x):
        x = relu(self.stem(x))
        skip = x
        x = relu(self.down(x))
        x = x + self.body(x)
        x = self.up(x)
        x = torch.cat([x, skip], 1)
        return self.head(x)


# Each line of DemoNet.forward, and how many blocks of the diagram exist once it has run.
CODE = [
    ("def forward(self, x):", 1),
    ("    x = relu(self.stem(x))", 2),
    ("    skip = x", 2),
    ("    x = relu(self.down(x))", 3),
    ("    x = x + self.body(x)", 5),
    ("    x = self.up(x)", 6),
    ("    x = torch.cat([x, skip], 1)", 7),
    ("    return self.head(x)", 8),
]

# Layer names in the code take the color of the block they make.
_TOKENS: dict[str, Kind] = {
    "self.stem": "conv",
    "self.down": "conv",
    "self.body": "conv",
    "self.head": "conv",
    "self.up": "deconv",
    "relu": "act",
}


def _ease(p: float) -> float:
    p = min(max(p, 0), 1)
    return p * p * (3 - 2 * p)


def _page(*parts: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'font-family="{escape(FONT)}"><rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>'
        + "".join(parts)
        + "</svg>"
    )


def _words(x: float, y: float, content: str, size: int = 30, *, bold=False, fill=INK) -> str:
    weight = ' font-weight="bold"' if bold else ""
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}"{weight} '
        f'text-anchor="middle">{escape(content)}</text>'
    )


def _code_line(text: str, x: float, y: float, fill: str) -> str:
    indent = len(text) - len(text.lstrip())
    rest = text.strip()
    spans = ""
    while rest:
        token = next((t for t in _TOKENS if rest.startswith(t)), None)
        if token:
            color = shade(FILL[_TOKENS[token]], -0.4) if fill == INK else fill
            spans += f'<tspan fill="{color}" font-weight="bold">{token}</tspan>'
            rest = rest[len(token) :]
        else:
            spans += escape(rest[0])
            rest = rest[1:]
    return (
        f'<text x="{x + indent * _CHARACTER:.1f}" y="{y}" font-size="20" '
        f'font-family="{escape(MONO)}" fill="{fill}" xml:space="preserve">{spans}</text>'
    )


def _figure(model: nn.Module, size: tuple[int, ...]):
    diagram = group(trace(model, size))
    scene = layout(diagram)
    drawing = compose(diagram, scene)
    return diagram, scene, drawing


def _top(shape: Shape) -> float:
    match shape:
        case Polygon(points=points) | Line(points=points):
            return min(y for _, y in points)
        case Circle(center=(_, y), radius=r):
            return y - r
        case Label(at=(_, y)):
            return y


def _bounds(shapes: list[Shape]) -> tuple[float, float, float, float]:
    """(left, top, right, bottom) of the shapes, not counting the width of text."""
    points: list[tuple[float, float]] = []
    for shape in shapes:
        match shape:
            case Polygon() | Line():
                points += shape.points
            case Circle(center=(x, y), radius=r):
                points += [(x - r, y - r), (x + r, y + r)]
            case Label(at=at):
                points.append(at)
    xs, ys = zip(*points, strict=True)
    return min(xs), min(ys), max(xs), max(ys)


def _placed(parts: str, x: float, y: float, scale: float, opacity: float = 1) -> str:
    return (
        f'<g transform="translate({x:.2f},{y:.2f}) scale({scale:.4f})" opacity="{opacity:.2f}">'
        f"{parts}</g>"
    )


def code_scene(per_line: int = 20, fade: int = 8, hold: int = 36) -> Iterator[str]:
    """forward() on the left, and the diagram growing as each line runs."""
    diagram, scene, drawing = _figure(DemoNet(), (3, 128, 128))
    stages = min(s.at[1] for s in drawing.shapes if isinstance(s, Label) and s.size == 13) - 14
    # Leave out the white page, the stage names and the legend: the code names the layers.
    shapes = [s for s in drawing.shapes[1:] if _top(s) < stages]

    drawn: list[set[Shape]] = []  # what the figure holds after each line
    for _, count in CODE:
        partial = replace(
            scene,
            boxes=scene.boxes[:count],
            arcs=tuple(a for a in scene.arcs if a.link.target < count),
            stages=(),
        )
        drawn.append(set(compose(diagram, partial).shapes))
    last = len(CODE) - 1
    appears = [next((i for i, d in enumerate(drawn) if s in d), last) for s in shapes]

    x0, y0, x1, y1 = _bounds(shapes)
    scale = min(1120 / (x1 - x0), 350 / (y1 - y0))
    left, top = WIDTH / 2 - (x0 + x1) / 2 * scale, 340 - y0 * scale

    def frame(line: int, opacity: float) -> str:
        parts = [
            f'<rect x="56" y="{46 + line * 32}" width="500" height="30" rx="5" fill="#fde7cf"/>'
        ]
        for i, (text, _) in enumerate(CODE):
            parts.append(_code_line(text, 74, 68 + i * 32, INK if i <= line else "#b4b4b4"))
        parts.append(_words(910, 150, "cutaway runs forward() once", 38, bold=True))
        parts.append(_words(910, 202, "and draws every step", 38, bold=True))
        old = "".join(element(s) for s, step in zip(shapes, appears, strict=True) if step < line)
        new = "".join(element(s) for s, step in zip(shapes, appears, strict=True) if step == line)
        parts.append(_placed(old, left, top, scale))
        parts.append(_placed(new, left, top + (1 - opacity) * 12, scale, opacity))
        return _page(*parts)

    for line in range(len(CODE)):
        for i in range(per_line):
            yield frame(line, _ease(i / fade))
    for _ in range(hold):
        yield frame(last, 1)


def tour_scene(pan: int = 120, zoom: int = 30, rest: int = 24, stack: int = 66) -> Iterator[str]:
    """A pan along ResNet-18, pulling back to all of it, then three more networks."""
    _, _, drawing = _figure(resnet18(), (3, 224, 224))
    body = "".join(map(element, drawing.shapes[1:]))
    close = 520 / drawing.height
    far = 1220 / drawing.width
    end = WIDTH - 30 - drawing.width * close
    title = _words(WIDTH / 2, 78, "ResNet-18, from torchvision", 34, bold=True)

    for i in range(pan):
        x = 30 + (end - 30) * _ease(i / (pan - 1))
        yield _page(_placed(body, x, 130, close), title)
    for i in range(zoom + rest):
        p = _ease(i / zoom)
        scale = close + (far - close) * p
        x = end + (30 - end) * p
        y = 130 + ((HEIGHT - drawing.height * far) / 2 - 130) * p
        yield _page(_placed(body, x, y, scale), title)

    others = [
        ("VGG-16", vgg16(), (3, 224, 224)),
        ("ResNet-50", resnet50(), (3, 224, 224)),
        ("U-Net", UNet(), (1, 256, 256)),
    ]
    rows = []
    for row, (name, model, size) in enumerate(others):
        _, _, other = _figure(model, size)
        scale = min(1220 / other.width, 180 / other.height)
        x = (WIDTH - other.width * scale) / 2
        y = 62 + row * 222
        drawn = "".join(map(element, other.shapes[1:]))
        rows.append(_words(WIDTH / 2, y - 14, name, 26, bold=True) + _placed(drawn, x, y, scale))
    for i in range(stack):
        shown = [
            f'<g opacity="{_ease((i - row * 10) / 10):.2f}">{content}</g>'
            for row, content in enumerate(rows)
        ]
        yield _page(*shown)


def end_card(length: int = 72) -> Iterator[str]:
    lines = [
        ("from cutaway import draw", 250),
        ('draw(model, (3, 224, 224)).save("model.png")', 300),
    ]
    for i in range(length):
        parts = [
            f'<text x="{WIDTH / 2}" y="{y}" font-size="32" font-family="{escape(MONO)}" '
            f'fill="{INK}" text-anchor="middle">{escape(text)}</text>'
            for text, y in lines
        ]
        parts.append(_words(WIDTH / 2, 420, "SVG, PNG or LaTeX from your PyTorch CNN", 34))
        parts.append(_words(WIDTH / 2, 520, "github.com/SPD-RYUK/cutaway", 28, fill="#666666"))
        yield _page(f'<g opacity="{_ease(i / 10):.2f}">{"".join(parts)}</g>')


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    video, gif = out / "demo.mp4", out / "demo.gif"
    encoder = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "image2pipe", "-framerate", str(FPS), "-i", "-",
         "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(video)],
        stdin=subprocess.PIPE,
    )  # fmt: skip
    assert encoder.stdin
    count = 0
    for scene in (code_scene(), tour_scene(), end_card()):
        for svg in scene:
            encoder.stdin.write(resvg_py.svg_to_bytes(svg_string=svg))
            count += 1
    encoder.stdin.close()
    if encoder.wait():
        raise SystemExit("ffmpeg failed")
    palette = "split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(video),
         "-vf", f"fps=12,scale=880:-1:flags=lanczos,{palette}", str(gif)],
        check=True,
    )  # fmt: skip
    print(f"{count} frames, {count / FPS:.1f} s -> {video.name}, {gif.name}")


if __name__ == "__main__":
    main(Path(__file__).resolve().parent / "media")
