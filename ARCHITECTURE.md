# Architecture

cutaway turns a PyTorch `nn.Module` into an SVG, PNG, or LaTeX (TikZ) diagram through a five-stage
pipeline. Each stage converts one immutable data structure into the next, and only the first stage
imports `torch`.

## Pipeline overview

```mermaid
flowchart LR
    M["nn.Module + input_size"] --> T["trace.py + axes.py<br/>Forward hooks & TorchFunctionMode"]
    T -->|"Graph (Nodes)"| G["group.py<br/>Fold, main path, stages, repeats"]
    G -->|"Diagram (Blocks + Links)"| L["layout.py<br/>Log-scale 3D boxes & shortcut arcs"]
    L -->|"Scene (Boxes + Arcs)"| D["drawing.py + style.py<br/>Shared shapes, labels & legend"]
    D -->|"Drawing (Shapes)"| S["svg.py"]
    D -->|"Drawing (Shapes)"| K["tikz.py"]
    S -->|"SVG string"| F["figure.py (Figure)"]
    K -->|"LaTeX doc"| F
    F -->|"save()"| SV[".svg"]
    F -->|"save() via resvg-py (2x)"| P[".png"]
    F -->|"save()"| TX[".tex"]
```

## Module map

| Module | Input | Output | Responsibility |
| --- | --- | --- | --- |
| `src/cutaway/trace.py` | `nn.Module`, `input_size` | `Graph` | Runs one blank `(1, *input_size)` forward pass using module hooks and `TorchFunctionMode`; records every layer and tensor op without mutating the model. **Only module that imports `torch`.** |
| `src/cutaway/axes.py` | Tensor shapes & op metadata | `Axes` (`batch`/`channel`/`sub`/`space`) | Pure-Python dimension tracking so channel-last layouts (e.g., ConvNeXt), squeezes, and reshapes keep accurate channel counts. |
| `src/cutaway/graph.py` | — | `Kind`, `Node`, `Graph` | Frozen dataclasses for the raw execution graph. |
| `src/cutaway/group.py` | `Graph`, `collapse` | `Diagram` (`Block`, `Link`) | Folds norms, activations, dropouts, and reshapes into adjacent blocks; extracts the main path (keeping 1×1 squeeze-and-excite branches off the spine); routes side paths as shortcuts; groups spatial stages; collapses consecutive identical composite modules (`×N`). |
| `src/cutaway/layout.py` | `Diagram` | `Scene` (`Box`, `Arc`) | Computes log-scale cabinet-projection box dimensions (channels → width, spatial dims → height/depth) and stacks non-overlapping shortcut arcs above spanned boxes. |
| `src/cutaway/style.py` | — | Palette, fonts, luminance helpers | Defines layer fills, typography fallbacks, activation name canonicalization, and `relative_luminance()` / `shade()`. |
| `src/cutaway/drawing.py` | `Diagram`, `Scene`, `title` | `Drawing` (`Shape` tuple) | Composes all polygons, lines, circles, arrowheads, channel/spatial labels, repeat brackets, stage headers, title, and a dynamic legend containing only layer kinds present in the model. |
| `src/cutaway/svg.py` | `Diagram`, `Scene`, `title` | SVG string | Serializes `Drawing` shapes into a responsive, XML-escaped SVG document. |
| `src/cutaway/tikz.py` | `Diagram`, `Scene`, `title` | LaTeX string | Serializes the same `Drawing` shapes into a standalone `\documentclass{standalone}` TikZ document with LaTeX special-character escaping. |
| `src/cutaway/figure.py` | `nn.Module`, `input_size`, options | `Figure` | Public entry point `draw()` and `Figure` wrapper with `.svg`, `.tikz`, `_repr_svg_()`, and `.save()` (including `resvg-py` 2× PNG export with font verification). |

## Design invariants

1. **Torch isolation:** `trace.py` is the only module that imports `torch`. Everything from
   `axes.py` onward operates on plain Python types and dataclasses.
2. **Non-destructive tracing:** `trace()` switches every module's `training` flag to `False`
   directly (avoiding custom `train()` overrides), runs under `torch.no_grad()`, clones and
   restores buffers in `finally`, unwraps `torch.compile` wrappers via `_orig_mod`, and deep-copies
   models containing `UninitializedParameter` / `UninitializedBuffer` (lazy layers).
3. **SVG and TikZ parity:** `svg.py` and `tikz.py` share one coordinate system (1 pt = 1 SVG unit,
   with TikZ setting `y=-1pt`) and consume the exact same `Drawing.shapes` tuple.
4. **Grayscale-safe palette:** Every distinct fill color in `style.FILL` differs in relative
   luminance by at least `0.07` (enforced by `tests/test_figure.py::test_colors_differ_in_grayscale`)
   so figures remain legible when printed in black and white.
5. **Fail-fast PNG text check:** Before rendering a PNG, `_to_png()` renders a probe digit via
   `resvg-py` and raises `RuntimeError` if no system sans-serif font is available, preventing
   silent figures with missing numbers.

## Gallery and demo media pipeline

- `gallery/build.py` draws VGG-16, ResNet-18, ResNet-50, and U-Net (`gallery/unet.py`) and writes
  `.svg`, `.png`, `.tex`, and `index.html` into `gallery/figures/`. CI compiles every `.tex` file
  with `pdflatex` to verify LaTeX validity.
- `gallery/video/export.py` extracts cutaway's exact ResNet-18 layout, colors, and saved PNG into a
  [raea](https://github.com/shinyobjectz/raea) project (`scene.tsx`, `audio.ts`, `textures.ts`,
  `data.ts`, `figure.png`, `shell-front.png`) to render `gallery/media/demo.mp4` and `demo.gif`.
  `tests/test_video.py` verifies the exported geometry matches cutaway's live ResNet-18 output.
