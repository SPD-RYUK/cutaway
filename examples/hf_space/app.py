"""Gradio demo app for cutaway (CPU-friendly, self-contained for Hugging Face Spaces)."""

from __future__ import annotations

import html
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import gradio as gr  # ty: ignore[import-not-found]
import torch
from torch import nn
from torchvision import models

from cutaway import Figure, TraceError, draw

Theme = Literal["light", "dark", "grayscale"]

OUTPUT_DIR = Path(tempfile.mkdtemp(prefix="cutaway_hf_"))
_MAX_LAYERS = 64
_MAX_CHANNELS = 4096
_MAX_KERNEL = 31


def _double_conv2d(channels_in: int, channels_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
        nn.Conv2d(channels_out, channels_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
    )


class UNet(nn.Module):
    """Four-level 2D U-Net with skip concatenations."""

    def __init__(self, channels_in: int = 1, classes: int = 2) -> None:
        super().__init__()
        self.encoder1 = _double_conv2d(channels_in, 64)
        self.encoder2 = _double_conv2d(64, 128)
        self.encoder3 = _double_conv2d(128, 256)
        self.encoder4 = _double_conv2d(256, 512)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = _double_conv2d(512, 1024)
        self.upconv4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.decoder4 = _double_conv2d(1024, 512)
        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.decoder3 = _double_conv2d(512, 256)
        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.decoder2 = _double_conv2d(256, 128)
        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.decoder1 = _double_conv2d(128, 64)
        self.head = nn.Conv2d(64, classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.encoder1(x)
        e2 = self.encoder2(self.pool(e1))
        e3 = self.encoder3(self.pool(e2))
        e4 = self.encoder4(self.pool(e3))
        x = self.bottleneck(self.pool(e4))
        x = self.decoder4(torch.cat([e4, self.upconv4(x)], dim=1))
        x = self.decoder3(torch.cat([e3, self.upconv3(x)], dim=1))
        x = self.decoder2(torch.cat([e2, self.upconv2(x)], dim=1))
        x = self.decoder1(torch.cat([e1, self.upconv1(x)], dim=1))
        return self.head(x)


def _double_conv3d(channels_in: int, channels_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(channels_in, channels_out, kernel_size=3, padding=1),
        nn.BatchNorm3d(channels_out),
        nn.ReLU(),
        nn.Conv3d(channels_out, channels_out, kernel_size=3, padding=1),
        nn.BatchNorm3d(channels_out),
        nn.ReLU(),
    )


class UNet3D(nn.Module):
    """Three-level 3D U-Net for volumetric segmentation."""

    def __init__(self, channels_in: int = 1, classes: int = 2, base_channels: int = 16) -> None:
        super().__init__()
        c = base_channels
        self.encoder1 = _double_conv3d(channels_in, c)
        self.encoder2 = _double_conv3d(c, c * 2)
        self.encoder3 = _double_conv3d(c * 2, c * 4)
        self.pool = nn.MaxPool3d(2)
        self.bottleneck = _double_conv3d(c * 4, c * 8)
        self.upconv3 = nn.ConvTranspose3d(c * 8, c * 4, kernel_size=2, stride=2)
        self.decoder3 = _double_conv3d(c * 8, c * 4)
        self.upconv2 = nn.ConvTranspose3d(c * 4, c * 2, kernel_size=2, stride=2)
        self.decoder2 = _double_conv3d(c * 4, c * 2)
        self.upconv1 = nn.ConvTranspose3d(c * 2, c, kernel_size=2, stride=2)
        self.decoder1 = _double_conv3d(c * 2, c)
        self.head = nn.Conv3d(c, classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.encoder1(x)
        e2 = self.encoder2(self.pool(e1))
        e3 = self.encoder3(self.pool(e2))
        x = self.bottleneck(self.pool(e3))
        x = self.decoder3(torch.cat([e3, self.upconv3(x)], dim=1))
        x = self.decoder2(torch.cat([e2, self.upconv2(x)], dim=1))
        x = self.decoder1(torch.cat([e1, self.upconv1(x)], dim=1))
        return self.head(x)


class AudioCNN1D(nn.Module):
    """Compact 1D waveform classifier using Conv1d blocks."""

    def __init__(self, channels_in: int = 1, classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels_in, 32, kernel_size=9, stride=2, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


MODEL_ZOO: dict[str, tuple[Callable[[], nn.Module], str]] = {
    "ResNet-18": (lambda: models.resnet18(weights=None), "3, 224, 224"),
    "ResNet-50": (lambda: models.resnet50(weights=None), "3, 224, 224"),
    "VGG-16": (lambda: models.vgg16(weights=None), "3, 224, 224"),
    "ConvNeXt-Tiny": (lambda: models.convnext_tiny(weights=None), "3, 224, 224"),
    "MobileNetV3-Large": (lambda: models.mobilenet_v3_large(weights=None), "3, 224, 224"),
    "EfficientNet-B0": (lambda: models.efficientnet_b0(weights=None), "3, 224, 224"),
    "GoogLeNet": (
        lambda: models.googlenet(weights=None, aux_logits=False, init_weights=True),
        "3, 224, 224",
    ),
    "RegNet-Y-400MF": (lambda: models.regnet_y_400mf(weights=None), "3, 224, 224"),
    "U-Net (2D)": (UNet, "1, 256, 256"),
    "3D U-Net (Conv3d)": (UNet3D, "1, 16, 32, 32"),
    "1D Audio CNN (Conv1d)": (AudioCNN1D, "1, 16000"),
}

DEFAULT_CUSTOM_SPEC = """\
# One layer per line (blank lines and # comments are ignored).
# Supported: conv, deconv, bn, relu, gelu, silu, pool, avgpool, upsample, dropout, flatten, linear
conv 3 32 k=3 s=1 p=1
bn 32
relu
pool k=2
conv 32 64 k=3 s=1 p=1
bn 64
relu
avgpool size=1
flatten
linear 64 10
"""


def _parse_int(value: str, *, label: str, minimum: int = 0, maximum: int = _MAX_CHANNELS) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{label} must be an integer, got {value!r}.") from exc
    if not (minimum <= parsed <= maximum):
        raise ValueError(f"{label} must be between {minimum} and {maximum}, got {parsed}.")
    return parsed


def _parse_kv(tokens: list[str], allowed: set[str]) -> dict[str, str]:
    options: dict[str, str] = {}
    for token in tokens:
        if "=" not in token:
            raise ValueError(f"Expected key=value option, got {token!r}.")
        key, val = token.split("=", 1)
        if key not in allowed:
            valid = ", ".join(sorted(allowed))
            raise ValueError(f"Unknown option {key!r} (expected one of: {valid}).")
        options[key] = val
    return options


def _build_custom_cnn(spec: str) -> nn.Sequential:
    layers: list[nn.Module] = []
    for lineno, raw_line in enumerate(spec.splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if len(layers) >= _MAX_LAYERS:
            raise ValueError(f"Custom builder supports at most {_MAX_LAYERS} layers.")
        parts = line.split()
        op = parts[0].lower()
        rest = parts[1:]
        try:
            if op in ("conv", "deconv"):
                if len(rest) < 2:
                    raise ValueError(f"`{op}` requires <in_ch> <out_ch> [k=..] [s=..] [p=..].")
                in_ch = _parse_int(rest[0], label="in_ch", minimum=1)
                out_ch = _parse_int(rest[1], label="out_ch", minimum=1)
                opts = _parse_kv(rest[2:], {"k", "s", "p"})
                default_k, default_s, default_p = (3, 1, 1) if op == "conv" else (2, 2, 0)
                k = _parse_int(
                    opts.get("k", str(default_k)), label="k", minimum=1, maximum=_MAX_KERNEL
                )
                s = _parse_int(
                    opts.get("s", str(default_s)), label="s", minimum=1, maximum=_MAX_KERNEL
                )
                p = _parse_int(
                    opts.get("p", str(default_p)), label="p", minimum=0, maximum=_MAX_KERNEL
                )
                cls = nn.Conv2d if op == "conv" else nn.ConvTranspose2d
                layers.append(cls(in_ch, out_ch, kernel_size=k, stride=s, padding=p))
            elif op == "bn":
                if len(rest) != 1:
                    raise ValueError("`bn` requires <channels>.")
                layers.append(nn.BatchNorm2d(_parse_int(rest[0], label="channels", minimum=1)))
            elif op == "relu" and not rest:
                layers.append(nn.ReLU())
            elif op == "gelu" and not rest:
                layers.append(nn.GELU())
            elif op == "silu" and not rest:
                layers.append(nn.SiLU())
            elif op == "pool":
                opts = _parse_kv(rest, {"k", "s"})
                k = _parse_int(opts.get("k", "2"), label="k", minimum=1, maximum=_MAX_KERNEL)
                s = _parse_int(opts.get("s", str(k)), label="s", minimum=1, maximum=_MAX_KERNEL)
                layers.append(nn.MaxPool2d(kernel_size=k, stride=s))
            elif op == "avgpool":
                opts = _parse_kv(rest, {"size"})
                size = _parse_int(opts.get("size", "1"), label="size", minimum=1, maximum=64)
                layers.append(nn.AdaptiveAvgPool2d(size))
            elif op == "upsample":
                opts = _parse_kv(rest, {"scale"})
                scale = _parse_int(opts.get("scale", "2"), label="scale", minimum=1, maximum=16)
                layers.append(nn.Upsample(scale_factor=scale))
            elif op == "dropout":
                opts = _parse_kv(rest, {"p"})
                prob = float(opts.get("p", "0.1"))
                if not (0.0 <= prob < 1.0):
                    raise ValueError(f"dropout p must be in [0, 1), got {prob}.")
                layers.append(nn.Dropout(p=prob))
            elif op == "flatten" and not rest:
                layers.append(nn.Flatten())
            elif op == "linear":
                if len(rest) != 2:
                    raise ValueError("`linear` requires <in_features> <out_features>.")
                in_f = _parse_int(rest[0], label="in_features", minimum=1, maximum=65536)
                out_f = _parse_int(rest[1], label="out_features", minimum=1, maximum=65536)
                layers.append(nn.Linear(in_f, out_f))
            else:
                raise ValueError(f"Unsupported layer syntax: {line!r}")
        except ValueError as exc:
            raise ValueError(f"Line {lineno}: {exc}") from exc
    if not layers:
        raise ValueError("Add at least one layer to the spec.")
    return nn.Sequential(*layers)


def _parse_input_size(raw: str) -> tuple[int, ...]:
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("Input size cannot be empty. Example: 3, 224, 224")
    if cleaned.startswith("(") and cleaned.endswith(")"):
        cleaned = cleaned[1:-1]
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    if not parts:
        raise ValueError("Input size must contain positive integers, e.g. 3, 224, 224.")
    try:
        dims = tuple(int(p) for p in parts)
    except ValueError as exc:
        raise ValueError("Input size must contain positive integers, e.g. 3, 224, 224.") from exc
    if any(d <= 0 for d in dims):
        raise ValueError("Input size must contain positive integers, e.g. 3, 224, 224.")
    return dims


def _wrap_svg_preview(svg: str, *, theme: str, transparent: bool) -> str:
    if transparent:
        if theme == "dark":
            bg = "repeating-conic-gradient(#1f2937 0% 25%, #111827 0% 50%) 50% / 16px 16px"
        else:
            bg = "repeating-conic-gradient(#e5e7eb 0% 25%, #f9fafb 0% 50%) 50% / 16px 16px"
    else:
        bg = "#111827" if theme == "dark" else "#ffffff"
    return (
        "<div style='overflow-x:auto; border:1px solid #d1d5db; border-radius:8px; "
        f"padding:16px; background:{bg};'>"
        f"{svg}"
        "</div>"
    )


def _error_html(message: str) -> str:
    escaped = html.escape(message)
    return (
        "<div style='border:1px solid #f59e0b; background:#fffbeb; color:#92400e; "
        "border-radius:8px; padding:12px; font-family:monospace; white-space:pre-wrap;'>"
        f"{escaped}</div>"
    )


def _export_figure(
    figure: Figure,
    *,
    theme: str,
    transparent: bool,
    tex_mode: str,
) -> tuple[str, str, str, str, str]:
    standalone = tex_mode == "Standalone"
    run_dir = Path(tempfile.mkdtemp(dir=OUTPUT_DIR))

    svg_path = run_dir / "diagram.svg"
    png_path = run_dir / "diagram.png"
    pdf_path = run_dir / "diagram.pdf"
    tex_path = run_dir / "diagram.tex"

    figure.save(svg_path)
    figure.save(png_path, scale=2)
    figure.save(pdf_path)
    figure.save(tex_path, standalone=standalone)

    preview = _wrap_svg_preview(figure.svg, theme=theme, transparent=transparent)
    return preview, str(svg_path), str(png_path), str(pdf_path), str(tex_path)


def _on_model_change(model_name: str) -> tuple[str, str]:
    _, default_size = MODEL_ZOO[model_name]
    return default_size, model_name


def render_zoo_model(
    model_name: str,
    input_size_text: str,
    title: str,
    collapse: bool,
    theme: Theme,
    transparent: bool,
    show_kernels: bool,
    tex_mode: str,
) -> tuple[str, str | None, str | None, str | None, str | None, str]:
    try:
        factory, _ = MODEL_ZOO[model_name]
        input_size = _parse_input_size(input_size_text)
        model = factory()
        figure = draw(
            model,
            input_size,
            title=title.strip() or None,
            collapse=collapse,
            theme=theme,
            transparent=transparent,
            show_kernels=show_kernels,
        )
        preview, svg_p, png_p, pdf_p, tex_p = _export_figure(
            figure,
            theme=theme,
            transparent=transparent,
            tex_mode=tex_mode,
        )
        status = f"Rendered {model_name} at input_size={input_size}. Hover over blocks for details."
        return preview, svg_p, png_p, pdf_p, tex_p, status
    except (TraceError, ValueError, RuntimeError) as exc:
        return _error_html(str(exc)), None, None, None, None, f"Error: {exc}"


def render_custom_spec(
    spec: str,
    input_size_text: str,
    title: str,
    collapse: bool,
    theme: Theme,
    transparent: bool,
    show_kernels: bool,
    tex_mode: str,
) -> tuple[str, str | None, str | None, str | None, str | None, str]:
    try:
        input_size = _parse_input_size(input_size_text)
        model = _build_custom_cnn(spec)
        figure = draw(
            model,
            input_size,
            title=title.strip() or None,
            collapse=collapse,
            theme=theme,
            transparent=transparent,
            show_kernels=show_kernels,
        )
        preview, svg_p, png_p, pdf_p, tex_p = _export_figure(
            figure,
            theme=theme,
            transparent=transparent,
            tex_mode=tex_mode,
        )
        status = f"Rendered custom CNN ({len(model)} layers) at input_size={input_size}."
        return preview, svg_p, png_p, pdf_p, tex_p, status
    except (TraceError, ValueError, RuntimeError) as exc:
        return _error_html(str(exc)), None, None, None, None, f"Error: {exc}"


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="cutaway — PyTorch CNN Diagrams") as demo:
        gr.Markdown(
            "# cutaway\n"
            "Trace a PyTorch CNN once and export a 3D diagram as SVG, PNG, PDF, or LaTeX TikZ. "
            "Hover any block in the preview to inspect its tooltip metadata."
        )

        with gr.Tabs():
            with gr.Tab("Model Zoo"):
                with gr.Row():
                    zoo_model = gr.Dropdown(
                        choices=list(MODEL_ZOO.keys()),
                        value="ResNet-18",
                        label="Model",
                    )
                    zoo_input = gr.Textbox(value="3, 224, 224", label="Input size (no batch dim)")
                    zoo_title = gr.Textbox(value="ResNet-18", label="Title")

                with gr.Row():
                    zoo_collapse = gr.Checkbox(value=True, label="Collapse repeated blocks (×N)")
                    zoo_transparent = gr.Checkbox(value=False, label="Transparent background")
                    zoo_kernels = gr.Checkbox(value=False, label="Show kernel sizes")
                    zoo_theme = gr.Radio(
                        choices=["light", "dark", "grayscale"],
                        value="light",
                        label="Theme",
                    )
                    zoo_tex_mode = gr.Radio(
                        choices=["Standalone", "Snippet"],
                        value="Standalone",
                        label=".tex export",
                    )

                zoo_btn = gr.Button("Render diagram", variant="primary")
                zoo_status = gr.Textbox(label="Status", interactive=False)
                zoo_preview = gr.HTML(label="Interactive SVG preview")

                with gr.Row():
                    zoo_svg = gr.File(label="SVG")
                    zoo_png = gr.File(label="PNG (2×)")
                    zoo_pdf = gr.File(label="PDF")
                    zoo_tex = gr.File(label="LaTeX / TikZ (.tex)")

                zoo_model.change(
                    fn=_on_model_change,
                    inputs=[zoo_model],
                    outputs=[zoo_input, zoo_title],
                )
                zoo_btn.click(
                    fn=render_zoo_model,
                    inputs=[
                        zoo_model,
                        zoo_input,
                        zoo_title,
                        zoo_collapse,
                        zoo_theme,
                        zoo_transparent,
                        zoo_kernels,
                        zoo_tex_mode,
                    ],
                    outputs=[zoo_preview, zoo_svg, zoo_png, zoo_pdf, zoo_tex, zoo_status],
                )

            with gr.Tab("Custom CNN Builder"):
                gr.Markdown(
                    "Describe a sequential 2D CNN safely with one layer per line (no arbitrary "
                    "Python execution). For full custom `nn.Module` classes with skip connections, "
                    "run `cutaway` locally or open `examples/cutaway_quickstart.ipynb` in Colab."
                )

                custom_spec = gr.Textbox(
                    value=DEFAULT_CUSTOM_SPEC,
                    label="Layer specification (up to 64 layers)",
                    lines=14,
                )
                with gr.Row():
                    custom_input = gr.Textbox(value="3, 32, 32", label="Input size (no batch dim)")
                    custom_title = gr.Textbox(value="TinyCNN", label="Title")

                with gr.Row():
                    custom_collapse = gr.Checkbox(value=True, label="Collapse repeated blocks (×N)")
                    custom_transparent = gr.Checkbox(value=False, label="Transparent background")
                    custom_kernels = gr.Checkbox(value=False, label="Show kernel sizes")
                    custom_theme = gr.Radio(
                        choices=["light", "dark", "grayscale"],
                        value="light",
                        label="Theme",
                    )
                    custom_tex_mode = gr.Radio(
                        choices=["Standalone", "Snippet"],
                        value="Standalone",
                        label=".tex export",
                    )

                custom_btn = gr.Button("Render custom CNN", variant="primary")
                custom_status = gr.Textbox(label="Status", interactive=False)
                custom_preview = gr.HTML(label="Interactive SVG preview")

                with gr.Row():
                    custom_svg = gr.File(label="SVG")
                    custom_png = gr.File(label="PNG (2×)")
                    custom_pdf = gr.File(label="PDF")
                    custom_tex = gr.File(label="LaTeX / TikZ (.tex)")

                custom_btn.click(
                    fn=render_custom_spec,
                    inputs=[
                        custom_spec,
                        custom_input,
                        custom_title,
                        custom_collapse,
                        custom_theme,
                        custom_transparent,
                        custom_kernels,
                        custom_tex_mode,
                    ],
                    outputs=[
                        custom_preview,
                        custom_svg,
                        custom_png,
                        custom_pdf,
                        custom_tex,
                        custom_status,
                    ],
                )

    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch()
