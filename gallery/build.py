"""Draw well-known networks and write a page that shows them.

    uv run python gallery/build.py            # writes gallery/figures/
    uv run python gallery/build.py some/dir   # writes somewhere else

torchvision is needed for the models. The weights are random: only shapes are drawn.
"""

import sys
from pathlib import Path
from string import Template

from torchvision.models import resnet18, resnet50, vgg16
from unet import UNet

from cutaway import draw

# file name, title, constructor, input size, how the page writes the constructor, note
MODELS = [
    (
        "vgg16",
        "VGG-16",
        vgg16,
        (3, 224, 224),
        "vgg16()",
        "A straight line of convolutions, halving the image five times.",
    ),
    (
        "resnet18",
        "ResNet-18",
        resnet18,
        (3, 224, 224),
        "resnet18()",
        "Shortcuts add each block's input back to its output.",
    ),
    (
        "resnet50",
        "ResNet-50",
        resnet50,
        (3, 224, 224),
        "resnet50()",
        "The deeper ResNet. Brackets mark blocks that repeat.",
    ),
    (
        "unet",
        "U-Net",
        UNet,
        (1, 256, 256),
        "UNet()",
        "Shrinks the image, then grows it back, joining features from the way down at each level.",
    ),
]

_SECTION = Template(
    """<section id="$name">
  <h2>$title</h2>
  <p>$note</p>
  <pre><code>draw($model, $size)</code></pre>
  <div class="figure"><img src="$name.svg" alt="3D diagram of $title"></div>
  <p class="files">
    <a href="$name.svg">SVG</a>
    <a href="$name.png">PNG</a>
    <a href="$name.tex">LaTeX (TikZ)</a>
  </p>
</section>
"""
)

_PAGE = Template(
    """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>cutaway gallery</title>
<style>
  body { margin: 0 auto; max-width: 72rem; padding: 2rem 1.25rem 4rem; color: #222;
         background: #fff; font: 1rem/1.55 system-ui, sans-serif; }
  h1 { margin-bottom: 0.25rem; }
  h2 { margin: 3rem 0 0.25rem; }
  pre { background: #f5f5f5; border-radius: 6px; padding: 0.6rem 0.9rem; overflow-x: auto; }
  .figure { overflow-x: auto; border: 1px solid #ddd; border-radius: 8px; padding: 0.5rem; }
  .figure img { display: block; }
  .files a { margin-right: 1rem; }
</style>
</head>
<body>
<header>
  <h1>cutaway gallery</h1>
  <p>Each figure below was made with one line of Python. Every number in it was measured by
  running the model once. Wide figures scroll sideways.</p>
</header>
$sections</body>
</html>
"""
)


def build(out_dir: Path) -> None:
    """Write index.html and, for every model, its .svg, .png and .tex files."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sections = []
    for name, title, constructor, size, written, note in MODELS:
        figure = draw(constructor(), size)  # exactly the call the page shows
        for suffix in ("svg", "png", "tex"):
            figure.save(out_dir / f"{name}.{suffix}")
        sections.append(
            _SECTION.substitute(name=name, title=title, note=note, model=written, size=size)
        )
    page = _PAGE.substitute(sections="".join(sections))
    (out_dir / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    default = Path(__file__).resolve().parent / "figures"
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else default)
