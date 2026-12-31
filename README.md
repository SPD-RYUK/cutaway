# cutaway

[![CI](https://github.com/SPD-RYUK/cutaway/actions/workflows/ci.yml/badge.svg)](https://github.com/SPD-RYUK/cutaway/actions/workflows/ci.yml)
![Python 3.10 or newer](https://img.shields.io/badge/python-3.10%2B-blue)
[![MIT license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

cutaway draws a PyTorch CNN as a 3D diagram you can put in a paper or on a slide. It runs your
model once on a blank image and draws each step. The channel counts and image sizes in the
figure are the ones that run produced.

![A closed box marked resnet18() is cut open. The blocks inside turn to face you and become the diagram cutaway saves.](gallery/media/demo.gif)

[Watch it at full quality (MP4, 16 seconds)](gallery/media/demo.mp4)

```python
from cutaway import draw

draw(model, input_size=(3, 224, 224)).save("model.png")
```

Save a `.svg` for the web, a `.png` for slides, or a `.tex` file of TikZ that you can edit in
LaTeX. Your model is left as it was.

## Install

cutaway is not on PyPI yet. Install it from GitHub with Python 3.10 or newer:

```bash
pip install git+https://github.com/SPD-RYUK/cutaway.git
```

This installs PyTorch and resvg-py too. You don't need a GPU, LaTeX or system libraries to
save SVG or PNG files.

## Draw a model

This example uses a model from torchvision, which you install separately.

```python
from torchvision.models import resnet18

from cutaway import draw

figure = draw(resnet18(), input_size=(3, 224, 224), title="ResNet-18")
figure.save("resnet18.svg")
```

In a Jupyter notebook, a `figure` on the last line of a cell displays itself.

| Argument | What it does |
|---|---|
| `input_size` | The shape of one input without the batch size, such as `(3, 224, 224)` |
| `title` | A heading above the diagram |
| `collapse` | `True`, the default, draws repeated blocks once with a ×N bracket. `False` draws them all |

If the model can't run on that size, `draw` raises `TraceError`. The message names the layer or
operation that failed and the shapes it received.

## Gallery

GitHub shrinks these to fit the page. Click one to open it at full size.

**VGG-16**

![VGG-16 diagram](gallery/figures/vgg16.svg)

**ResNet-18**

![ResNet-18 diagram](gallery/figures/resnet18.svg)

**U-Net**

![U-Net diagram](gallery/figures/unet.svg)

[gallery/figures](gallery/figures) has each of these, and ResNet-50, as SVG, PNG and TikZ.

## Read a diagram

| You see | It means |
|---|---|
| Color of a box | The kind of layer, named in the legend |
| Orange band on a box, or orange ring in a circle | An activation such as ReLU follows |
| Two names under a box | Two activations in a row |
| Number under a box | Channels |
| Tilted number | Image height and width, written once per stage |
| Circle with a plus, two bars or a cross | Add, concatenate or multiply |
| Line over the top | A shortcut. Its label says which layers it passes through, or how its shape changes |
| Bracket marked ×2 or more | Those blocks repeat that many times |
| Dashed grey box | A layer cutaway doesn't know, labelled with its type |

## What it can draw

cutaway is tested on simple CNNs, VGG-16, ResNet-18, ResNet-50 and U-Net. It also draws
GoogLeNet, MobileNetV3 and ConvNeXt.

## Limits

- Transformers aren't supported.
- DenseNet is too large to read. DenseNet-121 draws 189 blocks.
- For a model with several outputs, cutaway shows the path to one of them and warns you.
- A model can take only one input.
- Code that rearranges values with `einsum` may get wrong channel counts.
- Saving a PNG needs at least one font on your machine. Without one, cutaway raises an error.

## How it works

1. `trace.py` runs the model once on an all-zero input. PyTorch module hooks report each layer,
   and a `TorchFunctionMode` reports operations that aren't layers, such as `out += identity`.
   `axes.py` follows which dimension holds the channels.
2. `group.py` folds normalization and activations into the layer before them. The longest path
   from input to output becomes the main line, and other paths become shortcuts. Where a side
   path pools the image down to 1×1, as in squeeze-and-excite, the main line goes the other way.
   Blocks with the same image size form a stage, and identical modules in a row collapse into one.
3. `layout.py` sizes each box on a log scale. Channels set the width, and the image size sets
   the height and depth.
4. `drawing.py` makes one list of shapes and labels. `svg.py` and `tikz.py` write that list
   out, and resvg turns the SVG into a PNG.

## Development

You need [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/SPD-RYUK/cutaway.git
cd cutaway
uv run pytest
uv run ruff check
uv run ruff format --check
uv run ty check
```

CI runs these checks on Python 3.10 and 3.12, and compiles the TikZ figures with pdflatex.

To rebuild the gallery:

```bash
uv run python gallery/build.py
```

The demo video is made with [raea](https://github.com/shinyobjectz/raea). `gallery/video/scene.tsx` draws the boxes
from cutaway's own layout of ResNet-18 and ends on the PNG cutaway saves. Put its data into a
raea project, then render it there:

```bash
uv run python gallery/video/export.py ~/raea/cutaway/demo
cd ~/raea/cutaway/demo && raea render scene.tsx demo.mp4
```

## Credits

The look follows [PlotNeuralNet](https://github.com/HarisIqbal88/PlotNeuralNet) by Haris Iqbal.
[resvg](https://github.com/linebender/resvg) renders the PNG files through
[resvg-py](https://github.com/baseplate-admin/resvg-py).

## License

[MIT](LICENSE)
