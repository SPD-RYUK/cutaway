"""The one call that draws a model, and the figure it returns."""

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import resvg_py

from cutaway.group import group
from cutaway.layout import layout
from cutaway.pdf import render_pdf
from cutaway.style import FONT, ThemeName, get_theme
from cutaway.svg import render_svg
from cutaway.tikz import render_tikz
from cutaway.trace import trace

if TYPE_CHECKING:
    import torch
    from torch import nn


def _to_png(svg: str, *, scale: float = 2) -> bytes:
    """Render at ``scale`` times the SVG size, so the image stays sharp on slides."""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"scale must be positive, got {scale!r}")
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
    return resvg_py.svg_to_bytes(svg_string=svg, zoom=scale)


@dataclass(frozen=True)
class Figure:
    """A finished diagram. In a notebook it shows itself."""

    svg: str
    tikz: str  # a complete LaTeX document
    tikz_snippet: str = ""  # embeddable TikZ picture without preamble
    pdf: bytes = b""

    def __repr__(self) -> str:  # the default would print the whole SVG
        return '<cutaway.Figure: save it with .save("figure.png"), or .svg, .pdf or .tex>'

    def _repr_svg_(self) -> str:
        return self.svg

    def save(
        self,
        path: str | os.PathLike[str],
        *,
        scale: float = 2,
        standalone: bool = True,
    ) -> Path:
        """Write the figure to a .svg, .png, .pdf or .tex file, chosen by the file name."""
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix == ".svg":
            path.write_text(self.svg, encoding="utf-8")
        elif suffix == ".png":
            path.write_bytes(_to_png(self.svg, scale=scale))
        elif suffix == ".pdf":
            path.write_bytes(self.pdf)
        elif suffix == ".tex":
            path.write_text(self.tikz if standalone else self.tikz_snippet, encoding="utf-8")
        else:
            raise ValueError(f"cutaway saves .svg, .png, .pdf or .tex files, not '{path.name}'")
        return path


def draw(
    model: "nn.Module",
    input_size: "tuple[int, ...] | torch.Tensor",
    *,
    title: str | None = None,
    collapse: bool = True,
    theme: ThemeName = "light",
    transparent: bool = False,
    show_kernels: bool = False,
) -> Figure:
    """Draw a PyTorch CNN.

    Args:
        model: the network. It is left exactly as it was.
        input_size: the shape of one input without the batch size, e.g. ``(3, 224, 224)``,
            or an example batched input tensor.
        title: a heading above the diagram.
        collapse: draw identical repeated modules once, marked ×N.
        theme: color theme name (``"light"``, ``"dark"``, or ``"grayscale"``).
        transparent: omit the background rectangle so the figure sits transparently.
        show_kernels: show kernel size and non-unit stride under convolution blocks.

    Raises:
        TraceError: the model couldn't be run on an input of that size.
    """
    resolved_theme = get_theme(theme)
    diagram = group(trace(model, input_size), collapse=collapse)
    scene = layout(diagram, show_kernels=show_kernels)
    return Figure(
        svg=render_svg(
            diagram,
            scene,
            title=title,
            theme=resolved_theme,
            transparent=transparent,
            show_kernels=show_kernels,
        ),
        tikz=render_tikz(
            diagram,
            scene,
            title=title,
            theme=resolved_theme,
            transparent=transparent,
            show_kernels=show_kernels,
            standalone=True,
        ),
        tikz_snippet=render_tikz(
            diagram,
            scene,
            title=title,
            theme=resolved_theme,
            transparent=transparent,
            show_kernels=show_kernels,
            standalone=False,
        ),
        pdf=render_pdf(
            diagram,
            scene,
            title=title,
            theme=resolved_theme,
            transparent=transparent,
            show_kernels=show_kernels,
        ),
    )
