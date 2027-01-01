# Architecture

cutaway turns a PyTorch `nn.Module` into an SVG, PNG, vector PDF, or LaTeX (TikZ) diagram through
a five-stage pipeline. Each stage converts one immutable data structure into the next, and
`trace.py` is the only module in the core pipeline that imports `torch`.

## Pipeline overview

```mermaid
flowchart LR
    C["cli.py<br/>Target loader & flags"] --> F
    M["nn.Module + input_size<br/>(tuple or Tensor)"] --> T["trace.py + axes.py<br/>Forward hooks & TorchFunctionMode"]
    T -->|"Graph (Nodes)"| G["group.py<br/>Fold, main path, stages, repeats"]
    G -->|"Diagram (Blocks + Links)"| L["layout.py<br/>Log-scale 3D boxes, arcs, kernel labels"]
    L -->|"Scene (Boxes + Arcs)"| D["drawing.py + style.py<br/>Theme, Group tooltips, legend"]
    D -->|"Drawing (Shapes)"| S["svg.py"]
    D -->|"Drawing (Shapes)"| P["pdf.py"]
    D -->|"Drawing (Shapes)"| K["tikz.py"]
    S -->|"SVG string"| F["figure.py (Figure)"]
    P -->|"PDF bytes"| F
    K -->|"TikZ doc / snippet"| F
    F -->|"save()"| SV[".svg"]
    F -->|"save() via resvg-py"| PN[".png"]
    F -->|"save()"| PD[".pdf"]
    F -->|"save()"| TX[".tex"]
```

## Module map

| Module | Input | Output | Responsibility |
| --- | --- | --- | --- |
| `src/cutaway/trace.py` | `nn.Module`, `tuple[int, ...] \| torch.Tensor` | `Graph` | Runs one blank `(1, *input_size)` forward pass (or uses a caller-supplied batched `torch.Tensor`) via module hooks and `TorchFunctionMode`; recognizes `torch`, `torchvision`, `timm`, and `segmentation_models_pytorch` layers (including `RMSNorm`, `DropPath`, `LayerNorm2d`, `Swish`, `SelectAdaptivePool2d`, and stepping inside fused `BatchNormAct2d`). **Only module in the core pipeline that imports `torch`.** |
| `src/cutaway/axes.py` | Tensor shapes & op metadata | `Axes` (`batch`/`channel`/`sub`/`space`) | Pure-Python dimension tracking so channel-last layouts (e.g., ConvNeXt), squeezes, and reshapes keep accurate channel counts. |
| `src/cutaway/graph.py` | — | `Kind`, `Node`, `Graph` | Frozen dataclasses for the raw execution graph. |
| `src/cutaway/group.py` | `Graph`, `collapse` | `Diagram` (`Block`, `Link`) | Folds norms, activations, dropouts, and reshapes into adjacent blocks; extracts the main path (keeping 1×1 squeeze-and-excite branches off the spine); routes side paths as shortcuts; groups spatial stages; collapses consecutive identical composite modules (`×N`); carries kernel, stride, and tooltip metadata on each `Block`. |
| `src/cutaway/layout.py` | `Diagram`, `show_kernels` | `Scene` (`Box`, `Arc`) | Computes log-scale cabinet-projection box dimensions (channels → width, spatial dims → height/depth), optional `kernel_label()` spacing, and non-overlapping shortcut arcs above spanned boxes. |
| `src/cutaway/style.py` | Theme name | `Theme`, `THEMES`, `get_theme()` | Defines `light`, `dark`, and `grayscale` theme palettes (fills, background, ink, outline, line, circle stroke, face shading amounts), font fallbacks, activation name canonicalization, and `relative_luminance()` / `shade()`. |
| `src/cutaway/drawing.py` | `Diagram`, `Scene`, `title`, `theme`, `transparent`, `show_kernels` | `Drawing` (`Shape` tuple) | Composes polygons, lines, circles, arrowheads, channel/spatial/kernel labels, repeat brackets, stage headers, title, dynamic legend, and `Group` containers carrying module names and hover tooltips. Provides `flatten_shapes()` for non-hierarchical backends. |
| `src/cutaway/svg.py` | `Diagram`, `Scene`, options | SVG string | Serializes `Drawing` shapes into a responsive, XML-escaped SVG document, emitting `<g class="block" data-module="...">` with `<title>` hover tooltips. |
| `src/cutaway/pdf.py` | `Diagram`, `Scene`, options | PDF `bytes` | Flattens `Drawing` shapes via `flatten_shapes()` and writes a single-page vector PDF 1.4 document with Helvetica Type1 fonts and zero external dependencies. |
| `src/cutaway/tikz.py` | `Diagram`, `Scene`, options, `standalone` | LaTeX string | Flattens `Drawing` shapes and serializes them into either a standalone `\documentclass{standalone}` TikZ document or an embeddable `\input`-ready TikZ snippet with local color/style definitions and LaTeX escaping. |
| `src/cutaway/figure.py` | `nn.Module`, `input_size`, options | `Figure` | Public entry point `draw()` and `Figure` wrapper exposing `.svg`, `.pdf`, `.tikz`, `.tikz_snippet`, `_repr_svg_()`, and `.save(path, *, scale=2, standalone=True)` (with `resvg-py` PNG export and font verification). |
| `src/cutaway/cli.py` | CLI args (`module:Symbol` or `file.py:Symbol`) | Exit code & saved file | Optional `cutaway` command-line entry point exposing shape parsing, theme/transparency/kernel flags, `--scale`, `--snippet`, `--no-collapse`, `--title`, and `--open`. Imports `torch.nn` lazily when resolving targets so `cutaway --help` stays fast. |

## Design invariants

1. **Torch isolation:** `trace.py` is the only module in the core pipeline that imports `torch`.
   Everything from `axes.py` onward operates on plain Python types and dataclasses. (`cli.py`
   imports `torch.nn` lazily only when checking or instantiating the requested target.)
2. **Non-destructive tracing:** `trace()` switches every module's `training` flag to `False`
   directly (avoiding custom `train()` overrides), runs under `torch.no_grad()`, clones and
   restores buffers in `finally`, unwraps `torch.compile` wrappers via `_orig_mod`, and deep-copies
   models containing `UninitializedParameter` / `UninitializedBuffer` (lazy layers). Passing a
   batched `torch.Tensor` avoids adding an extra batch dimension; passing a 4-tuple whose leading
   dimension is `1` triggers an actionable `TraceError` hint.
3. **SVG, PDF, and TikZ parity:** `svg.py`, `pdf.py`, and `tikz.py` share one coordinate system
   (1 pt = 1 SVG unit, with TikZ setting `y=-1pt` and PDF flipping `y` against page height) and
   consume the exact same `Drawing.shapes` tuple (`pdf.py` and `tikz.py` unwrap `Group` nodes via
   `flatten_shapes()`).
4. **Grayscale-safe themes and contrast:** Every distinct fill color in every theme in
   `style.THEMES` (`light`, `dark`, `grayscale`) differs in relative luminance by at least `0.07`,
   and each theme's `ink` against `background` meets WCAG AA contrast (`>= 4.5`), enforced by
   `tests/test_style.py`.
5. **Fail-fast PNG text check:** Before rendering a PNG, `_to_png()` renders a probe digit via
   `resvg-py` and raises `RuntimeError` if no system sans-serif font is available, preventing
   silent figures with missing numbers.

## Gallery and demo media pipeline

- `gallery/build.py` draws 11 reference models — `vgg16`, `resnet18`, `resnet50`, `unet`
  (`gallery/unet.py`), `convnext_tiny`, `mobilenet_v3_large`, `efficientnet_b0`, `googlenet`,
  `regnet_y_400mf`, `unet3d`, and `audio_cnn_1d` (`gallery/models_extra.py`) — writing `.svg`,
  `-dark.svg`, `.png`, `.pdf`, `.tex`, and the Visual Atlas `index.html` into `gallery/figures/`.
  CI compiles every `.tex` file with `pdflatex`, and `.github/workflows/pages.yml` deploys
  `gallery/figures/` to GitHub Pages.
- `gallery/video/export.py` extracts cutaway's exact ResNet-18 layout, colors, and saved PNG into a
  [raea](https://github.com/shinyobjectz/raea) project (`scene.tsx`, `audio.ts`, `textures.ts`,
  `data.ts`, `figure.png`, `shell-front.png`) to render `gallery/media/demo.mp4`.
  `tests/test_video.py` verifies the exported geometry matches cutaway's live ResNet-18 output.
