"""Gradio demo app for cutaway (CPU-friendly, self-contained for Hugging Face Spaces)."""

from __future__ import annotations

import ast
import html
import os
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

CUSTOM_CODE_ENV = "CUTAWAY_ALLOW_CUSTOM_CODE"
ALLOW_CUSTOM_CODE = os.environ.get(CUSTOM_CODE_ENV) == "1"
OUTPUT_DIR = Path(tempfile.mkdtemp(prefix="cutaway_hf_"))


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

DEFAULT_CUSTOM_CODE = """\
import torch
from torch import nn


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(64, 10)

    def forward(self, x):
        x = self.features(x)
        return self.head(torch.flatten(x, 1))


model = TinyCNN()
input_size = (3, 32, 32)
"""


def _parse_input_size(raw: str) -> tuple[int, ...]:
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("Input size cannot be empty. Example: 3, 224, 224")
    if cleaned.startswith("(") and cleaned.endswith(")"):
        parsed = ast.literal_eval(cleaned)
        if not isinstance(parsed, tuple) or not all(isinstance(d, int) and d > 0 for d in parsed):
            raise ValueError("Input size must be positive integers, e.g. (3, 224, 224).")
        return parsed
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    dims = tuple(int(p) for p in parts)
    if not dims or any(d <= 0 for d in dims):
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
    stem: str,
    theme: str,
    transparent: bool,
    tex_mode: str,
) -> tuple[str, str, str, str, str]:
    safe_stem = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in stem.lower()).strip("_")
    safe_stem = safe_stem or "diagram"
    standalone = tex_mode == "Standalone"

    svg_path = OUTPUT_DIR / f"{safe_stem}.svg"
    png_path = OUTPUT_DIR / f"{safe_stem}.png"
    pdf_path = OUTPUT_DIR / f"{safe_stem}.pdf"
    tex_path = OUTPUT_DIR / f"{safe_stem}.tex"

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
            stem=model_name,
            theme=theme,
            transparent=transparent,
            tex_mode=tex_mode,
        )
        status = f"Rendered {model_name} at input_size={input_size}. Hover over blocks for details."
        return preview, svg_p, png_p, pdf_p, tex_p, status
    except (TraceError, ValueError, RuntimeError) as exc:
        return _error_html(str(exc)), None, None, None, None, f"Error: {exc}"


def render_custom_code(
    code: str,
    title: str,
    collapse: bool,
    theme: Theme,
    transparent: bool,
    show_kernels: bool,
    tex_mode: str,
) -> tuple[str, str | None, str | None, str | None, str | None, str]:
    if not ALLOW_CUSTOM_CODE:
        msg = (
            f"Custom code execution is disabled on this server for safety. "
            f"Set {CUSTOM_CODE_ENV}=1 only in a trusted or isolated sandbox, "
            "or run cutaway locally / in Google Colab."
        )
        return _error_html(msg), None, None, None, None, msg

    namespace: dict[str, object] = {}
    try:
        exec(compile(code, "<custom_module>", "exec"), namespace)  # noqa: S102
        model = namespace.get("model")
        input_size = namespace.get("input_size")
        if not isinstance(model, nn.Module):
            raise ValueError("Define a variable named `model` that is a torch.nn.Module.")
        if not isinstance(input_size, (tuple, list, torch.Tensor)):
            raise ValueError(
                "Define `input_size` as a tuple of positive ints or a batched torch.Tensor."
            )
        if isinstance(input_size, list):
            input_size = tuple(input_size)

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
            stem=title.strip() or "custom_model",
            theme=theme,
            transparent=transparent,
            tex_mode=tex_mode,
        )
        shape_info = (
            f"tensor{tuple(input_size.shape)}"
            if isinstance(input_size, torch.Tensor)
            else str(input_size)
        )
        status = f"Rendered custom model with input_size={shape_info}."
        return preview, svg_p, png_p, pdf_p, tex_p, status
    except Exception as exc:  # noqa: BLE001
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

            with gr.Tab("Custom nn.Module"):
                notice = (
                    f"**Execution enabled** (`{CUSTOM_CODE_ENV}=1`). "
                    "Only run trusted code in an isolated environment."
                    if ALLOW_CUSTOM_CODE
                    else (
                        "**Safety notice:** Running arbitrary Python is **disabled by default** "
                        f"on public deployments. Set `{CUSTOM_CODE_ENV}=1` only in a trusted, "
                        "isolated sandbox—or install `cutaway` locally / use the quickstart "
                        "notebook in Google Colab."
                    )
                )
                gr.Markdown(notice)

                custom_code = gr.Code(
                    value=DEFAULT_CUSTOM_CODE,
                    language="python",
                    label="Define `model` (nn.Module) and `input_size`",
                    lines=22,
                )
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

                custom_btn = gr.Button("Render custom module", variant="primary")
                custom_status = gr.Textbox(label="Status", interactive=False)
                custom_preview = gr.HTML(label="Interactive SVG preview")

                with gr.Row():
                    custom_svg = gr.File(label="SVG")
                    custom_png = gr.File(label="PNG (2×)")
                    custom_pdf = gr.File(label="PDF")
                    custom_tex = gr.File(label="LaTeX / TikZ (.tex)")

                custom_btn.click(
                    fn=render_custom_code,
                    inputs=[
                        custom_code,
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
