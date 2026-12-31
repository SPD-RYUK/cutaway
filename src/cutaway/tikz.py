"""Write the figure as a TikZ picture, in a LaTeX document of its own.

One unit is one point, and y is flipped, so the positions are the same numbers as in SVG.
"""

from collections.abc import Iterable

from cutaway.drawing import Circle, Label, Line, Polygon, Shape, compose
from cutaway.group import Diagram
from cutaway.layout import Point, Scene
from cutaway.style import INK

# Characters that mean something to LaTeX, or that pdflatex cannot read as they are.
_ESCAPES = str.maketrans(
    {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "×": r"$\times$",
        "→": r"$\rightarrow$",
    }
)

_PREAMBLE = r"""\documentclass{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{tikz}
\renewcommand{\familydefault}{\sfdefault}"""


def _color(color: str) -> str:
    return "c" + color.removeprefix("#").upper()


def _path(points: Iterable[Point]) -> str:
    return " -- ".join(f"({x:.1f},{y:.1f})" for x, y in points)


def _command(shape: Shape) -> str:
    match shape:
        case Polygon(points, fill, outline, dashed):
            if not outline:
                return rf"\fill[{_color(fill)}] {_path(points)} -- cycle;"
            dash = ", dash pattern=on 3pt off 2pt" if dashed else ""
            return (
                rf"\filldraw[fill={_color(fill)}, draw={_color(outline)}, line width=0.8pt{dash}] "
                f"{_path(points)} -- cycle;"
            )
        case Line(points, color, width, corner):
            bends = f", rounded corners={corner}pt" if corner else ""
            return rf"\draw[draw={_color(color)}, line width={width}pt{bends}] {_path(points)};"
        case Circle((x, y), radius, fill, outline, width):
            circle = f"({x:.1f},{y:.1f}) circle[radius={radius:.1f}pt];"
            if not outline:
                return rf"\fill[{_color(fill)}] {circle}"
            style = f"fill={_color(fill)}, draw={_color(outline)}, line width={width}pt"
            return rf"\filldraw[{style}] {circle}"
        case Label((x, y), content, size, centered, bold, angle):
            font = rf"\fontsize{{{size}}}{{{size + 2}}}\selectfont" + (r"\bfseries" if bold else "")
            anchor = "base" if centered else "base west"
            turn = f", rotate={angle}" if angle else ""
            return (
                rf"\node[anchor={anchor}, text={_color(INK)}, font={font}{turn}] "
                rf"at ({x:.1f},{y:.1f}) {{{content.translate(_ESCAPES)}}};"
            )


def _colors(shapes: Iterable[Shape]) -> list[str]:
    used = {INK}
    for shape in shapes:
        match shape:
            case Polygon(fill=fill, outline=outline) | Circle(fill=fill, outline=outline):
                used |= {fill, outline or fill}
            case Line(color=color):
                used.add(color)
    return sorted({color.upper() for color in used})


def render_tikz(diagram: Diagram, scene: Scene, *, title: str | None = None) -> str:
    """The whole figure as a LaTeX document that compiles on its own."""
    shapes = compose(diagram, scene, title=title).shapes
    definitions = [rf"\definecolor{{{_color(c)}}}{{HTML}}{{{c[1:]}}}" for c in _colors(shapes)]
    return "\n".join(
        [
            _PREAMBLE,
            *definitions,
            r"\begin{document}",
            r"\begin{tikzpicture}[x=1pt, y=-1pt, line join=round, inner sep=0pt, outer sep=0pt]",
            *map(_command, shapes),
            r"\end{tikzpicture}",
            r"\end{document}",
            "",
        ]
    )
