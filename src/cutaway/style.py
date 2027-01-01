"""Colors, themes, and type. Each theme's fills differ in lightness for grayscale clarity."""

from dataclasses import dataclass
from typing import Literal

from cutaway.graph import Kind

ThemeName = Literal["light", "dark", "grayscale"]


@dataclass(frozen=True)
class Theme:
    """Color palette and face-shading amounts for rendering a figure."""

    name: ThemeName
    fill: dict[Kind, str]
    background: str
    ink: str
    outline: str
    line: str
    circle_stroke: str
    top_shade: float
    side_shade: float


THEMES: dict[ThemeName, Theme] = {
    "light": Theme(
        name="light",
        fill={
            "input": "#ebebeb",
            "conv": "#fcd990",
            "act": "#f0a04b",  # also the stripe for an activation folded into a block
            "pool": "#b23a26",
            "linear": "#8a6fb8",
            "deconv": "#5b9bd5",
            "upsample": "#5b9bd5",
            "norm": "#bfbfbf",
            "dropout": "#bfbfbf",
            "reshape": "#bfbfbf",
            "other": "#bfbfbf",  # drawn with a dashed outline
            "add": "#ffffff",
            "concat": "#ffffff",
            "multiply": "#ffffff",
        },
        background="#ffffff",
        ink="#222222",  # text
        outline="#3a3a3a",  # box edges
        line="#555555",  # connectors and shortcuts
        circle_stroke="#000000",
        top_shade=0.35,
        side_shade=-0.18,
    ),
    "dark": Theme(
        name="dark",
        fill={
            "input": "#dde4ec",
            "conv": "#f5cb6e",
            "act": "#f09941",
            "pool": "#c23c30",
            "linear": "#9575da",
            "deconv": "#56a3eb",
            "upsample": "#56a3eb",
            "norm": "#b2bcc9",
            "dropout": "#b2bcc9",
            "reshape": "#b2bcc9",
            "other": "#b2bcc9",
            "add": "#1c2128",
            "concat": "#1c2128",
            "multiply": "#1c2128",
        },
        background="#0f1117",
        ink="#e6edf3",
        outline="#242936",
        line="#9ca3af",
        circle_stroke="#e6edf3",
        top_shade=0.22,
        side_shade=-0.28,
    ),
    "grayscale": Theme(
        name="grayscale",
        fill={
            "input": "#e6e6e6",
            "conv": "#d2d2d2",
            "act": "#bababa",
            "pool": "#525252",
            "linear": "#767676",
            "deconv": "#929292",
            "upsample": "#929292",
            "norm": "#a6a6a6",
            "dropout": "#a6a6a6",
            "reshape": "#a6a6a6",
            "other": "#a6a6a6",
            "add": "#ffffff",
            "concat": "#ffffff",
            "multiply": "#ffffff",
        },
        background="#ffffff",
        ink="#111111",
        outline="#222222",
        line="#444444",
        circle_stroke="#111111",
        top_shade=0.30,
        side_shade=-0.20,
    ),
}


def get_theme(name: str) -> Theme:
    """Return a named theme, or raise ValueError listing valid names."""
    for theme_name, theme in THEMES.items():
        if theme_name == name:
            return theme
    valid = ", ".join(THEMES)
    raise ValueError(f"Unknown theme {name!r}; expected one of: {valid}")


_DEFAULT = THEMES["light"]
FILL: dict[Kind, str] = _DEFAULT.fill
INK = _DEFAULT.ink  # text
OUTLINE = _DEFAULT.outline  # box edges
LINE = _DEFAULT.line  # connectors and shortcuts
# Named fallbacks matter: without a match the PNG converter leaves text out.
FONT = "Helvetica, Arial, 'Liberation Sans', 'DejaVu Sans', sans-serif"


_ACTIVATIONS = {
    name.lower(): name
    for name in "ReLU ReLU6 LeakyReLU PReLU RReLU ELU SELU CELU GELU SiLU Mish Sigmoid "
    "Hardsigmoid Tanh Hardtanh Hardswish Softmax LogSoftmax Softplus Softsign LogSigmoid "
    "GLU".split()
}


def activation_name(label: str) -> str:
    """One spelling for an activation: the function "leaky_relu_" is the layer "LeakyReLU"."""
    return _ACTIVATIONS.get(label.replace("_", "").lower(), label)


def relative_luminance(color: str) -> float:
    """How light ``#rrggbb`` looks in grayscale, from 0 (black) to 1 (white)."""

    def linear(channel: int) -> float:
        value = channel / 255
        return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4

    red, green, blue = (linear(int(color[i : i + 2], 16)) for i in (1, 3, 5))
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def shade(color: str, amount: float) -> str:
    """Mix a color with white (amount > 0) or with black (amount < 0)."""
    target = 255 if amount > 0 else 0
    channels = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(c + (target - c) * abs(amount)):02x}" for c in channels)
