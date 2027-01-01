# cutaway

[![CI](https://github.com/SPD-RYUK/cutaway/actions/workflows/ci.yml/badge.svg)](https://github.com/SPD-RYUK/cutaway/actions/workflows/ci.yml)
![Python 3.11 or newer](https://img.shields.io/badge/python-3.11%2B-blue)
[![MIT license](https://img.shields.io/badge/license-MIT-green)](https://github.com/SPD-RYUK/cutaway/blob/main/LICENSE)

cutaway draws a PyTorch CNN as a 3D diagram you can put in a paper or on a slide. It runs your
model once on a blank image and draws each step. The channel counts and image sizes in the
figure are the ones that run produced.

https://github.com/user-attachments/assets/c6b13d2f-a54d-4530-b4c5-b05c86ea358f

> If the inline player doesn't load, [watch or download the demo (MP4 — 1280×720, 30 fps, 16 s)](https://github.com/SPD-RYUK/cutaway/blob/main/gallery/media/demo.mp4).

```python
from cutaway import draw

draw(model, input_size=(3, 224, 224)).save("model.png")
```

Save a `.svg` for the web, a `.png` for slides, or a `.tex` file of TikZ that you can edit in
LaTeX. Your model is left as it was.

## Install

cutaway is not on PyPI yet. Install it from GitHub with Python 3.11 or newer:

```bash
pip install git+https://github.com/SPD-RYUK/cutaway.git
```

Or with [uv](https://docs.astral.sh/uv/):

```bash
uv add git+https://github.com/SPD-RYUK/cutaway.git
```

This installs PyTorch (`>=2.0`) and `resvg-py` (`>=0.2`) too. You don't need a GPU, LaTeX, or
system libraries to save SVG or PNG files.

## Draw a model

This example uses a model from `torchvision`, which you install separately.

```python
from torchvision.models import resnet18

from cutaway import draw

figure = draw(resnet18(), input_size=(3, 224, 224), title="ResNet-18")
figure.save("resnet18.svg")
```

In a Jupyter notebook, a `figure` on the last line of a cell displays itself via `_repr_svg_()`.

### API reference

cutaway exports three public symbols: `draw`, `Figure`, and `TraceError`.

#### `draw(model, input_size, *, title=None, collapse=True) -> Figure`

| Argument | Type | Default | What it does |
| --- | --- | --- | --- |
| `model` | `torch.nn.Module` | required | The network to trace. Its `training` flags and buffers are restored after tracing. |
| `input_size` | `tuple[int, ...]` | required | Shape of one input without the batch size, such as `(3, 224, 224)` |
| `title` | `str` or `None` | `None` | Heading drawn above the diagram |
| `collapse` | `bool` | `True` | `True` draws consecutive identical modules once with a `×N` bracket; `False` draws every block |

If the model cannot run on `input_size`, `draw()` raises `TraceError`. The message names the
layer or operation that failed and the tensor shapes it received.

#### `Figure`

| Attribute / Method | Description |
| --- | --- |
| `figure.save(path)` | Writes `.svg`, `.png`, or `.tex` (chosen by file extension) and returns a `pathlib.Path`. Raises `ValueError` for unsupported extensions. |
| `figure.svg` | Complete SVG document as a string |
| `figure.tikz` | Standalone LaTeX (`\documentclass{standalone}`) TikZ document as a string |
| `figure._repr_svg_()` | Returns `figure.svg` for inline rendering in Jupyter notebooks |

### Output formats

| Extension | Output | Extra requirements | Best for |
| --- | --- | --- | --- |
| `.svg` | Responsive vector SVG | None | Web pages, READMEs, vector editors |
| `.png` | Raster PNG rendered at `2×` zoom via `resvg-py` | At least one system sans-serif font | Slides, docs, quick sharing |
| `.tex` | Standalone TikZ (`lmodern` + `tikz`) | `pdflatex`, `texlive-latex-extra`, `texlive-pictures`, `lmodern` (to compile) | LaTeX papers, editable vector figures |

## Gallery

GitHub shrinks these to fit the page. Click one to open it at full size.

**VGG-16**

![VGG-16 diagram](https://raw.githubusercontent.com/SPD-RYUK/cutaway/main/gallery/figures/vgg16.svg)

**ResNet-18**

![ResNet-18 diagram](https://raw.githubusercontent.com/SPD-RYUK/cutaway/main/gallery/figures/resnet18.svg)

**U-Net**

![U-Net diagram](https://raw.githubusercontent.com/SPD-RYUK/cutaway/main/gallery/figures/unet.svg)

[gallery/figures](https://github.com/SPD-RYUK/cutaway/tree/main/gallery/figures) has each of these, and ResNet-50, as SVG, PNG, and TikZ.

## Read a diagram

| You see | It means |
| --- | --- |
| Color of a box | The kind of layer, named in the legend (shades differ in grayscale luminance so figures survive black-and-white printing) |
| Orange band on a box, or orange ring in a circle | An activation such as ReLU follows |
| Two names under a box | Two activations in a row |
| Number under a box | Channels |
| Tilted number | Image height and width, written once per stage |
| Circle with a plus, two bars, or a cross | Add, concatenate, or multiply |
| Line over the top | A shortcut. Its label says which layers it passes through, or how its shape changes |
| Bracket marked `×2` or more | Those blocks repeat that many times |
| Dashed grey box | A layer cutaway doesn't know, labelled with its type |

## What it can draw

cutaway is tested on simple CNNs, VGG-16, ResNet-18, ResNet-50, and U-Net. It also draws
GoogLeNet, MobileNetV3, and ConvNeXt.

## Limits

- Transformers aren't supported.
- DenseNet is too large to read. DenseNet-121 draws 189 blocks.
- For a model with several outputs, cutaway shows the path to one of them and warns you.
- A model can take only one input.
- Code that rearranges values with `einsum` may get wrong channel counts.
- Saving a PNG needs at least one font on your machine. Without one, cutaway raises an error.

## How it works

```mermaid
flowchart LR
    M["nn.Module + input_size"] --> T["trace.py + axes.py"]
    T -->|"Graph"| G["group.py"]
    G -->|"Diagram"| L["layout.py"]
    L -->|"Scene"| D["drawing.py + style.py"]
    D -->|"Drawing"| S["svg.py"]
    D -->|"Drawing"| K["tikz.py"]
    S -->|"SVG string"| F["Figure"]
    K -->|"TikZ doc"| F
    F -->|"save()"| SV[".svg"]
    F -->|"save() via resvg-py"| PN[".png"]
    F -->|"save()"| TX[".tex"]
```

1. `trace.py` runs the model once on an all-zero input. PyTorch module hooks report each layer,
   and a `TorchFunctionMode` reports operations that aren't layers, such as `out += identity`.
   `axes.py` follows which dimension holds the channels.
2. `group.py` folds normalization and activations into the layer before them. The longest path
   from input to output becomes the main line, and other paths become shortcuts. Where a side
   path pools the image down to `1×1`, as in squeeze-and-excite, the main line goes the other way.
   Blocks with the same image size form a stage, and identical modules in a row collapse into one.
3. `layout.py` sizes each box on a log scale. Channels set the width, and the image size sets
   the height and depth.
4. `drawing.py` makes one list of shapes and labels. `svg.py` and `tikz.py` write that list
   out, and `resvg-py` turns the SVG into a PNG.

See [ARCHITECTURE.md](https://github.com/SPD-RYUK/cutaway/blob/main/ARCHITECTURE.md) for the full module map and design invariants.

## Troubleshooting & FAQ

- **`TraceError` mentioning no batch dimension or a shape mismatch:** Pass `input_size` *with*
  channels and *without* the batch size—use `(3, 224, 224)`, not `(224, 224)` (missing channels,
  which triggers the unbatched-image error) or `(1, 3, 224, 224)` (extra batch dimension). cutaway
  prepends a batch dimension of `1` automatically.
- **`RuntimeError: no usable font was found` when saving `.png`:** Minimal Linux containers often
  ship without system fonts. Install a sans-serif font package (for example `fonts-dejavu-core` or
  `fonts-liberation` on Debian/Ubuntu), or save as `.svg` / `.tex`.
- **A custom `nn.Module` shows up as a dashed grey box:** Leaf modules that aren't standard
  PyTorch/torchvision layer classes are drawn as `"other"` blocks labelled with their class name.
  If a container module wraps standard PyTorch layers as child submodules, cutaway traces inside
  it automatically.
- **Does `draw()` change `BatchNorm` running stats or `training` mode?** No. `trace()` sets
  `training = False` directly, runs under `torch.no_grad()`, and restores all module training
  flags and buffers in a `finally` block. `torch.compile` wrappers are unwrapped via `_orig_mod`,
  and models with lazy layers are deep-copied before tracing.
- **Compiling a `.tex` file fails locally:** Saved `.tex` files use `\documentclass{standalone}`,
  `lmodern`, and `tikz`. On Debian/Ubuntu, install
  `texlive-latex-extra texlive-pictures lmodern`, then run `pdflatex figure.tex`.

For more help, see [SUPPORT.md](https://github.com/SPD-RYUK/cutaway/blob/main/SUPPORT.md).

## Development

You need [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/SPD-RYUK/cutaway.git
cd cutaway
uv sync --locked
uv run pytest
uv run ruff check
uv run ruff format --check
uv run ty check
```

CI runs these checks across Python 3.11–3.13, verifies the built wheel, and compiles the TikZ
gallery figures with `pdflatex`.

To rebuild the gallery:

```bash
uv run python gallery/build.py
```

The demo video is made with [raea](https://github.com/shinyobjectz/raea). `gallery/video/scene.tsx`
draws the boxes from cutaway's own layout of ResNet-18 and ends on the PNG cutaway saves. Export
its data into a raea project, then render it there:

```bash
uv run python gallery/video/export.py ~/raea/cutaway/demo
cd ~/raea/cutaway/demo && raea render scene.tsx demo.mp4
```

See [CONTRIBUTING.md](https://github.com/SPD-RYUK/cutaway/blob/main/CONTRIBUTING.md) for guidelines on tests, commits, and pull requests.

## Project docs & governance

- [Architecture](https://github.com/SPD-RYUK/cutaway/blob/main/ARCHITECTURE.md) · [Changelog](https://github.com/SPD-RYUK/cutaway/blob/main/CHANGELOG.md) · [Roadmap](https://github.com/SPD-RYUK/cutaway/blob/main/ROADMAP.md)
- [Contributing](https://github.com/SPD-RYUK/cutaway/blob/main/CONTRIBUTING.md) · [Code of Conduct](https://github.com/SPD-RYUK/cutaway/blob/main/CODE_OF_CONDUCT.md) · [Security Policy](https://github.com/SPD-RYUK/cutaway/blob/main/SECURITY.md) · [Support](https://github.com/SPD-RYUK/cutaway/blob/main/SUPPORT.md) · [Maintainers](https://github.com/SPD-RYUK/cutaway/blob/main/MAINTAINERS.md)
- **Citing cutaway:** If you use cutaway diagrams in a paper, use GitHub's **Cite this
  repository** button or [CITATION.cff](https://github.com/SPD-RYUK/cutaway/blob/main/CITATION.cff).

## Credits

The look follows [PlotNeuralNet](https://github.com/HarisIqbal88/PlotNeuralNet) by Haris Iqbal.
[resvg](https://github.com/linebender/resvg) renders the PNG files through
[resvg-py](https://github.com/baseplate-admin/resvg-py).

## License

[MIT](https://github.com/SPD-RYUK/cutaway/blob/main/LICENSE)
