"""Put what the demo video needs into a raea project folder.

    uv run python gallery/video/export.py ~/raea/cutaway/demo Geist.woff2 SourceCodePro-Bold.ttf

The font files are optional: Geist for the words and Source Code Pro for the code, both open
source. Without them raea uses its own font. Then, in that folder, run
``raea render scene.tsx out.mp4``. The video draws the boxes itself, from cutaway's own layout
of ResNet-18, and ends on the PNG that cutaway saves.
"""

import json
import shutil
import sys
from pathlib import Path
from typing import Any

from torchvision.models import resnet18

from cutaway import draw
from cutaway.drawing import compose
from cutaway.group import group
from cutaway.layout import SKEW, layout
from cutaway.style import FILL, shade
from cutaway.trace import trace

HERE = Path(__file__).resolve().parent
_PAD = 16  # room between the closed shell and what is inside it


def _part(x: float, width: float, color: str) -> dict[str, Any]:
    return {
        "x": x,
        "w": width,
        "front": color,
        "top": shade(color, 0.35),
        "side": shade(color, -0.18),
    }


def _data() -> dict[str, Any]:
    diagram = group(trace(resnet18(), (3, 224, 224)))
    scene = layout(diagram)
    drawing = compose(diagram, scene)  # the figure exactly as cutaway saves it
    shift = (drawing.width - scene.width) / 2  # compose centres the diagram on the page

    blocks: list[dict[str, Any]] = []
    for box in scene.boxes:
        block = diagram.blocks[box.block]
        x = box.x + shift
        parts = [_part(x, box.width, FILL[block.kind])]
        if block.activation and box.depth:
            band = min(max(box.width * 0.3, 3), box.width * 0.5)  # as drawing.py does it
            parts.append(_part(x + box.width - band, band, FILL["act"]))
        blocks.append(
            {
                "kind": block.kind,
                "channels": block.channels,
                "x": x,
                "y": box.y,
                "w": box.width,
                "h": box.height,
                "d": box.depth,
                "parts": parts,
                "activated": block.activation is not None,
            }
        )

    arcs: list[dict[str, Any]] = [
        {
            "source": a.link.source,
            "target": a.link.target,
            "points": [[x + shift, y] for x, y in a.points],
        }
        for a in scene.arcs
    ]
    deepest = max(b["d"] for b in blocks)
    shell = {
        "x0": blocks[0]["x"] - _PAD,
        "x1": blocks[-1]["x"] + blocks[-1]["w"] + _PAD,
        # High enough to hide the shortcuts too, which run above the blocks.
        "y0": min([b["y"] for b in blocks] + [a["points"][1][1] for a in arcs]) - _PAD,
        "y1": max(b["y"] + b["h"] for b in blocks) + _PAD,
        "z0": -_PAD,
        "z1": deepest + _PAD,
    }
    return {
        "width": drawing.width,
        "height": drawing.height,
        "skew": SKEW,
        "blocks": blocks,
        "arcs": arcs,
        "shell": shell,
    }


def _fonts(folder: Path, fonts: list[Path]) -> str:
    """The source of fonts.ts, which lists the font files the scene loads."""
    imports = []
    for number, font in enumerate(fonts):
        shutil.copy(font, folder / f"font{number}{font.suffix}")
        imports.append(f'import face{number} from "./font{number}{font.suffix}";\n')
    names = ", ".join(f"face{number}" for number in range(len(fonts)))
    return "".join(imports) + f"export default [{names}];\n"


def export(folder: Path, fonts: list[Path] | None = None) -> None:
    """Write what the scene imports, and copy the scene and its brief, into ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "fonts.ts").write_text(_fonts(folder, fonts or []), encoding="utf-8")
    source = f"export default {json.dumps(_data())};\n"
    (folder / "data.ts").write_text(source, encoding="utf-8")
    draw(resnet18(), (3, 224, 224)).save(folder / "figure.png")
    for name in ("scene.tsx", "brief.md"):
        shutil.copy(HERE / name, folder / name)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    export(Path(sys.argv[1]).expanduser(), [Path(f).expanduser() for f in sys.argv[2:]])
