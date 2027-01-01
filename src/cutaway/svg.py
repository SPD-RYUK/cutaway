"""Write the figure as SVG."""

import math
from collections.abc import Iterable
from xml.sax.saxutils import escape

from cutaway.drawing import Circle, Group, Label, Line, Polygon, Shape, compose
from cutaway.group import Diagram
from cutaway.layout import Point, Scene
from cutaway.style import FONT, THEMES, Theme


def _xy(point: Point) -> str:
    return f"{point[0]:.1f},{point[1]:.1f}"


def _points(points: Iterable[Point]) -> str:
    return " ".join(map(_xy, points))


def _towards(start: Point, end: Point, distance: float) -> Point:
    """The point that far from ``start`` on the way to ``end``."""
    step = distance / math.dist(start, end)
    return start[0] + (end[0] - start[0]) * step, start[1] + (end[1] - start[1]) * step


def _path(line: Line) -> str:
    commands = [f"M{_xy(line.points[0])}"]
    for before, bend, after in zip(line.points, line.points[1:], line.points[2:], strict=False):
        if line.corner:
            commands.append(f"L{_xy(_towards(bend, before, line.corner))}")
            commands.append(f"Q{_xy(bend)} {_xy(_towards(bend, after, line.corner))}")
        else:
            commands.append(f"L{_xy(bend)}")
    commands.append(f"L{_xy(line.points[-1])}")
    return " ".join(commands)


def _element(shape: Shape) -> str:
    match shape:
        case Group(module, tooltip, shapes):
            escaped_module = escape(module, {'"': "&quot;"})
            data_attr = f' data-module="{escaped_module}"' if module else ""
            title_el = f"<title>{escape(tooltip)}</title>" if tooltip else ""
            children = "".join(map(_element, shapes))
            return f'<g class="block"{data_attr}>{title_el}{children}</g>'
        case Polygon(points, fill, outline, dashed):
            edge = ""
            if outline:
                edge = f' stroke="{outline}" stroke-width="0.8" stroke-linejoin="round"'
            dash = ' stroke-dasharray="3 2"' if dashed else ""
            return f'<polygon points="{_points(points)}" fill="{fill}"{edge}{dash}/>'
        case Line():
            return (
                f'<path d="{_path(shape)}" fill="none" stroke="{shape.color}" '
                f'stroke-width="{shape.width}"/>'
            )
        case Circle((x, y), radius, fill, outline, width):
            edge = f' stroke="{outline}" stroke-width="{width}"' if outline else ""
            return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius:.1f}" fill="{fill}"{edge}/>'
        case Label((x, y), content, size, centered, bold, angle, color):
            extra = ' font-weight="bold"' if bold else ""
            if angle:
                extra += f' transform="rotate({-angle} {x:.1f} {y:.1f})"'
            anchor = "middle" if centered else "start"
            return (
                f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" '
                f'fill="{color}"{extra}>{escape(content)}</text>'
            )


def render_svg(
    diagram: Diagram,
    scene: Scene,
    *,
    title: str | None = None,
    theme: Theme = THEMES["light"],
    transparent: bool = False,
    show_kernels: bool = False,
) -> str:
    """The whole figure as one SVG document."""
    drawing = compose(
        diagram,
        scene,
        title=title,
        theme=theme,
        transparent=transparent,
        show_kernels=show_kernels,
    )
    opening = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{drawing.width}" '
        f'height="{drawing.height}" viewBox="0 0 {drawing.width} {drawing.height}" '
        f'font-family="{escape(FONT)}" style="max-width: 100%; height: auto">'
    )
    return "\n".join([opening, *map(_element, drawing.shapes), "</svg>"])
