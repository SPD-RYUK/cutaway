"""Colors and type. The fills differ in lightness, so they survive grayscale printing."""

from cutaway.graph import Kind

FILL: dict[Kind, str] = {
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
}

INK = "#222222"  # text
OUTLINE = "#3a3a3a"  # box edges
LINE = "#555555"  # connectors and shortcuts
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
