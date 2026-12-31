# cutaway

Draw a PyTorch CNN as a 3D architecture diagram, in one line.

![ResNet-18 drawn by cutaway](gallery/figures/resnet18.png)

```python
draw(model, input_size=(3, 224, 224)).save("model.png")  # or .svg, or .tex for LaTeX
```

Every number in the figure comes from running your model once on a blank input, and your
model is left as it was. The style follows
[PlotNeuralNet](https://github.com/HarisIqbal88/PlotNeuralNet), without writing LaTeX by hand.

## Install

You need Python 3.10 or newer. Install from source:

```bash
git clone https://github.com/SPD-RYUK/cutaway.git
pip install ./cutaway
```

This also installs PyTorch and resvg-py. SVG and PNG need no GPU, LaTeX or system libraries.

## Use

This example also needs torchvision.

```python
from torchvision.models import resnet18

from cutaway import draw

figure = draw(resnet18(), input_size=(3, 224, 224))
figure.save("resnet18.svg")  # .svg, .png or .tex
```

In a Jupyter notebook, `figure` shows itself.

- `input_size` is the shape of one input without the batch size: `(channels, height, width)`.
- `title="..."` adds a heading.
- `collapse=False` draws every block, including repeated ones.
- If the model can't run on that size, you get a `TraceError` naming the layer and the shape
  it received.

## Reading a figure

| You see | It means |
|---|---|
| Box colour | The kind of layer (see the legend) |
| Orange band on a box, or orange ring in a circle | An activation such as ReLU follows |
| Two names under a box | Two activations in a row |
| Number under a box | Channels |
| Tilted number | Image size, written once per stage |
| ⊕, ‖ in a circle, ⊗ | Add, concatenate, multiply |
| Line over the top | A shortcut; its label says what the data passes through, or how its shape changes |
| Bracket with ×2, ×3... | Those blocks repeat that many times |
| Dashed grey box | A layer cutaway doesn't know, labelled with its type |

## Supported models

Tested: simple CNNs, VGG-16, ResNet-18, ResNet-50 and U-Net. GoogLeNet, MobileNetV3 and
ConvNeXt also draw.

See the [gallery](gallery/figures/) (open `gallery/figures/index.html` in a browser).

## Limits

- Made for CNNs. Transformers aren't supported.
- Densely connected networks are too large to read: DenseNet-121 draws 189 blocks.
- A model with several outputs shows the path to one of them, with a warning.
- cutaway follows which dimension holds the channels through reshapes, `permute`,
  `squeeze`, averaging and matrix products. Code that rearranges values with `einsum` can
  still be labelled wrongly.
- PNG export needs at least one font installed, and stops with an error if there is none.

## How it works

Four steps, each in its own file under `src/cutaway/`:

1. **Trace** (`trace.py`). Run the model once on an all-zero input. Module hooks report each
   layer, and a `TorchFunctionMode` reports the operations that aren't layers, such as
   `out += identity`. The result is a graph: every step, its output shape and what fed it.
   `axes.py` keeps track of which dimension holds the channels. This is the only step that
   uses PyTorch.
2. **Group** (`group.py`). Fold normalization and activations into the layer before them.
   The longest path from input to output becomes the main line (avoiding side routes that
   shrink the image to 1×1), and other routes into it become shortcuts. Neighbouring blocks of the same image size form a stage. Identical
   modules in a row collapse into one, marked ×N.
3. **Lay out** (`layout.py`). Size each block on a log scale (channels set the width, image
   size sets the height and depth), place the blocks left to right and route shortcuts above.
4. **Draw** (`drawing.py`, then `svg.py` or `tikz.py`). Build one list of shapes and labels
   and write it as SVG or TikZ. The PNG is the SVG rendered by resvg.

## Development

```bash
uv run pytest
uv run ruff check
uv run ruff format --check
uv run ty check
uv run python gallery/build.py  # rebuild gallery/figures
```

## License

[MIT](LICENSE)
