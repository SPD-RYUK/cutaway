"""Put what the demo video needs into a raea project folder.

    uv run python gallery/video/export.py ~/raea/cutaway/demo Geist.woff2 SourceCodePro-Bold.ttf

The font files are optional: Geist for the words and Source Code Pro for the code, both open
source. Without them raea uses its own font. Then, in that folder, run
``raea render scene.tsx out.mp4``. The video draws the boxes in path-traced 3D from cutaway's
own layout of ResNet-18, and lands on the figure cutaway saves.
"""

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import resvg_py
from torchvision.models import resnet18

from cutaway.drawing import compose
from cutaway.group import group
from cutaway.layout import SKEW, layout
from cutaway.style import FILL, shade
from cutaway.svg import render_svg
from cutaway.trace import trace

HERE = Path(__file__).resolve().parent
_PAD = 16  # room between the closed shell and what is inside it
_PLATE_W = 2048
_PLATE_H = 256


def _part(x: float, width: float, color: str) -> dict[str, Any]:
    return {
        "x": x,
        "w": width,
        "front": color,
        "top": shade(color, 0.35),
        "side": shade(color, -0.18),
    }


def _build() -> tuple[dict[str, Any], str]:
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
                "size": list(block.size),
                "stage": block.stage,
                "repeat": block.repeat,
                "activation": block.activation,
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
            "label": a.link.label or "",
            "points": [[x + shift, y] for x, y in a.points],
        }
        for a in scene.arcs
    ]
    stages: list[dict[str, Any]] = [
        {"name": name, "start": start + shift, "end": end + shift}
        for name, start, end in scene.stages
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
    data = {
        "width": drawing.width,
        "height": drawing.height,
        "skew": SKEW,
        "blocks": blocks,
        "arcs": arcs,
        "stages": stages,
        "shell": shell,
    }
    return data, render_svg(diagram, scene)


def _shell_front_svg(shell: dict[str, float], stages: list[dict[str, Any]]) -> str:
    """Silk-screened anodized front plate mapped onto the closed 3D housing."""
    w, h = _PLATE_W, _PLATE_H
    ticks = [
        f'<line x1="{int(i * (w / 32))}" y1="0" x2="{int(i * (w / 32))}" '
        f'y2="{14 if i % 4 == 0 else 7}" stroke="#2f3540" stroke-width="1.5"/>'
        f'<line x1="{int(i * (w / 32))}" y1="{h - (14 if i % 4 == 0 else 7)}" '
        f'x2="{int(i * (w / 32))}" y2="{h}" stroke="#2f3540" stroke-width="1.5"/>'
        for i in range(1, 32)
    ]
    sx0, sx1 = shell["x0"], shell["x1"]
    stage_lines = [
        f'<line x1="{((st["start"] - sx0) / (sx1 - sx0)) * w:.1f}" y1="22" '
        f'x2="{((st["start"] - sx0) / (sx1 - sx0)) * w:.1f}" y2="{h - 22}" '
        'stroke="#282d37" stroke-width="1.3" stroke-dasharray="4 6"/>'
        for st in stages[1:]
    ]
    mono = "Source Code Pro, 'DejaVu Sans Mono', 'Liberation Mono', monospace"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}">'
        '<defs><linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0%" stop-color="#252932"/><stop offset="10%" stop-color="#1d2028"/>'
        '<stop offset="88%" stop-color="#181b22"/><stop offset="100%" stop-color="#12141a"/>'
        "</linearGradient></defs>"
        f'<rect width="{w}" height="{h}" fill="url(#bg)"/>'
        f'<line x1="0" y1="2" x2="{w}" y2="2" stroke="#3c4250" stroke-width="2.5"/>'
        f'<line x1="0" y1="{h - 2}" x2="{w}" y2="{h - 2}" stroke="#0d0f13" stroke-width="3"/>'
        f"{''.join(ticks)}{''.join(stage_lines)}"
        f'<rect x="28" y="34" width="5" height="{h - 68}" rx="2" fill="#c4432b"/>'
        '<circle cx="58" cy="44" r="5" fill="none" stroke="#454c5b" stroke-width="2"/>'
        f'<circle cx="58" cy="{h - 44}" r="5" fill="none" stroke="#454c5b" stroke-width="2"/>'
        f'<text x="116" y="168" font-family="{mono}" font-weight="700" font-size="118" '
        'fill="#f4f6f9" letter-spacing="-1">resnet18()</text>'
        '<line x1="940" y1="128" x2="1570" y2="128" stroke="#2d323e" stroke-width="1.5"/>'
        f'<text x="1605" y="114" font-family="{mono}" font-weight="700" font-size="25" '
        'fill="#778091" letter-spacing="2">PYTORCH · NN.MODULE</text>'
        f'<text x="1605" y="152" font-family="{mono}" font-weight="700" font-size="23" '
        'fill="#545c6c" letter-spacing="1.5">INPUT (3, 224, 224)</text>'
        f'<circle cx="{w - 44}" cy="44" r="5" fill="none" stroke="#454c5b" stroke-width="2"/>'
        f'<circle cx="{w - 44}" cy="{h - 44}" r="5" fill="none" stroke="#454c5b" '
        'stroke-width="2"/>'
        "</svg>"
    )


def _fonts(folder: Path, fonts: list[Path]) -> str:
    """The source of fonts.ts, which lists the font files the scene loads."""
    imports = []
    for number, font in enumerate(fonts):
        shutil.copy(font, folder / f"font{number}{font.suffix}")
        imports.append(f'import face{number} from "./font{number}{font.suffix}";\n')
    names = ", ".join(f"face{number}" for number in range(len(fonts)))
    return "".join(imports) + f"export default [{names}];\n"


def export(folder: Path, fonts: list[Path] | None = None) -> None:
    """Write what the scene imports, and copy the scene modules and brief, into ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    font_list = fonts or []
    (folder / "fonts.ts").write_text(_fonts(folder, font_list), encoding="utf-8")
    data, svg = _build()
    (folder / "data.ts").write_text(f"export default {json.dumps(data)};\n", encoding="utf-8")
    # Render cutaway's saved figure at 3x so close-up inspection stays vector-crisp.
    (folder / "figure.png").write_bytes(resvg_py.svg_to_bytes(svg, zoom=3))
    plate_svg = _shell_front_svg(data["shell"], data["stages"])
    plate_png = (
        resvg_py.svg_to_bytes(plate_svg, font_files=[str(f) for f in font_list])
        if font_list
        else resvg_py.svg_to_bytes(plate_svg)
    )
    (folder / "shell-front.png").write_bytes(plate_png)
    for name in ("scene.tsx", "audio.ts", "textures.ts", "brief.md"):
        shutil.copy(HERE / name, folder / name)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    export(Path(sys.argv[1]).expanduser(), [Path(f).expanduser() for f in sys.argv[2:]])
