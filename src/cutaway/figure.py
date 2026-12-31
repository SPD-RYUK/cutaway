"""The one call that draws a model, and the figure it returns."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import resvg_py

from cutaway.group import group
from cutaway.layout import layout
from cutaway.style import FONT
from cutaway.svg import render_svg
from cutaway.tikz import render_tikz
from cutaway.trace import trace

if TYPE_CHECKING:
    from torch import nn


def _to_png(svg: str) -> bytes:
    """Render at twice the size, so the image stays sharp on slides."""
    # The converter leaves text out without complaint when it finds no font, and a
    # figure missing its numbers is worse than none. So draw one digit and check.
    page = '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">{}</svg>'
    digit = f'<text x="2" y="15" font-family="{FONT}">8</text>'
    if resvg_py.svg_to_bytes(svg_string=page.format(digit)) == resvg_py.svg_to_bytes(
        svg_string=page.format("")
    ):
        raise RuntimeError(
            "no usable font was found, so the PNG would have no text. "
            "Install a sans-serif font, or save as .svg instead."
        )
    return resvg_py.svg_to_bytes(svg_string=svg, zoom=2)


@dataclass(frozen=True)
class Figure:
    """A finished diagram. In a notebook it shows itself."""

    svg: str
    tikz: str  # a complete LaTeX document

    def __repr__(self) -> str:  # the default would print the whole SVG
        return '<cutaway.Figure: save it with .save("figure.png"), or .svg or .tex>'

    def _repr_svg_(self) -> str:
        return self.svg

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Write the figure to a .svg, .png or .tex file, chosen by the file name."""
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix == ".svg":
            path.write_text(self.svg, encoding="utf-8")
        elif suffix == ".png":
            path.write_bytes(_to_png(self.svg))
        elif suffix == ".tex":
            path.write_text(self.tikz, encoding="utf-8")
        else:
            raise ValueError(f"cutaway saves .svg, .png or .tex files, not '{path.name}'")
        return path


def draw(
    model: "nn.Module",
    input_size: tuple[int, ...],
    *,
    title: str | None = None,
    collapse: bool = True,
) -> Figure:
    """Draw a PyTorch CNN.

    Args:
        model: the network. It is left exactly as it was.
        input_size: the shape of one input without the batch size, e.g. ``(3, 224, 224)``.
        title: a heading above the diagram.
        collapse: draw identical repeated modules once, marked ×N.

    Raises:
        TraceError: the model couldn't be run on an input of that size.
    """
    diagram = group(trace(model, input_size), collapse=collapse)
    scene = layout(diagram)
    return Figure(render_svg(diagram, scene, title=title), render_tikz(diagram, scene, title=title))
