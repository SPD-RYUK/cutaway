"""Tests for the cutaway command-line interface."""

from __future__ import annotations

import struct
import webbrowser
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from cutaway.cli import main

REPO_ROOT = Path(__file__).resolve().parent.parent
SVG_NS = "{http://www.w3.org/2000/svg}"


def _texts_of(svg: str) -> list[str]:
    return [t.text or "" for t in ET.fromstring(svg).iter(f"{SVG_NS}text")]


def test_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])
    assert exc_info.value.code == 0
    out = capsys.readouterr().out
    assert "cutaway" in out
    assert "--input-size" in out


def test_module_target_and_default_output(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    code = main(["models:TinyCNN", "-s", "3,32,32"])
    assert code == 0
    saved = tmp_path / "TinyCNN.svg"
    assert saved.is_file()
    assert capsys.readouterr().out.strip() == "TinyCNN.svg"
    assert saved.read_text(encoding="utf-8").startswith("<svg")


@pytest.mark.parametrize(
    ("target", "size"),
    [
        (f"{REPO_ROOT / 'tests' / 'models.py'}:TinyCNN", "3,32,32"),
        (f"{REPO_ROOT / 'gallery' / 'unet.py'}:UNet", "1x64x64"),
    ],
)
def test_file_target_and_size_separators(tmp_path, target, size):
    out = tmp_path / "out.svg"
    assert main([target, "-s", size, "-o", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("<svg")


def test_instance_target(tmp_path):
    model_file = tmp_path / "instance_mod.py"
    model_file.write_text(
        "from torch import nn\nMODEL = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1))\n",
        encoding="utf-8",
    )
    out = tmp_path / "inst.svg"
    assert main([f"{model_file}:MODEL", "-s", "3×16×16", "-o", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("<svg")


def test_save_all_formats_and_snippet(tmp_path):
    svg = tmp_path / "m.svg"
    png = tmp_path / "m.png"
    pdf = tmp_path / "m.pdf"
    tex = tmp_path / "m.tex"
    snippet = tmp_path / "m_snippet.tex"

    assert main(["models:TinyCNN", "-s", "3,32,32", "-o", str(svg)]) == 0
    assert main(["models:TinyCNN", "-s", "3,32,32", "-o", str(png)]) == 0
    assert main(["models:TinyCNN", "-s", "3,32,32", "-o", str(pdf)]) == 0
    assert main(["models:TinyCNN", "-s", "3,32,32", "-o", str(tex)]) == 0
    assert main(["models:TinyCNN", "-s", "3,32,32", "-o", str(snippet), "--snippet"]) == 0

    assert svg.read_text(encoding="utf-8").startswith("<svg")
    assert png.read_bytes()[:4] == b"\x89PNG"
    assert pdf.read_bytes()[:4] == b"%PDF"
    assert "\\documentclass" in tex.read_text(encoding="utf-8")
    snippet_text = snippet.read_text(encoding="utf-8")
    assert "\\documentclass" not in snippet_text
    assert "\\begin{tikzpicture}" in snippet_text


def test_visual_flags_title_scale_and_no_collapse(tmp_path):
    base_svg = tmp_path / "base.svg"
    dark_svg = tmp_path / "dark.svg"
    trans_svg = tmp_path / "trans.svg"
    kern_svg = tmp_path / "kern.svg"
    scaled_png = tmp_path / "scaled.png"
    collapsed_svg = tmp_path / "collapsed.svg"
    expanded_svg = tmp_path / "expanded.svg"

    assert main(["models:TinyCNN", "-s", "3,32,32", "-o", str(base_svg)]) == 0
    assert (
        main(
            [
                "models:TinyCNN",
                "-s",
                "3,32,32",
                "--theme",
                "dark",
                "--title",
                "My Tiny Net",
                "-o",
                str(dark_svg),
            ]
        )
        == 0
    )
    assert main(["models:TinyCNN", "-s", "3,32,32", "--transparent", "-o", str(trans_svg)]) == 0
    assert main(["models:TinyCNN", "-s", "3,32,32", "--show-kernels", "-o", str(kern_svg)]) == 0
    assert main(["models:TinyCNN", "-s", "3,32,32", "--scale", "3", "-o", str(scaled_png)]) == 0
    assert main(["models:TwoStages", "-s", "3,16,16", "-o", str(collapsed_svg)]) == 0
    assert (
        main(["models:TwoStages", "-s", "3,16,16", "--no-collapse", "-o", str(expanded_svg)]) == 0
    )

    base_text = base_svg.read_text(encoding="utf-8")
    dark_text = dark_svg.read_text(encoding="utf-8")
    assert dark_text != base_text
    assert "My Tiny Net" in _texts_of(dark_text)
    assert trans_svg.read_text(encoding="utf-8").startswith("<svg")
    assert kern_svg.read_text(encoding="utf-8").startswith("<svg")
    assert expanded_svg.read_text(encoding="utf-8") != collapsed_svg.read_text(encoding="utf-8")

    root = ET.fromstring(base_text)
    png_bytes = scaled_png.read_bytes()
    width, height = struct.unpack(">II", png_bytes[16:24])
    assert (width, height) == (3 * int(root.attrib["width"]), 3 * int(root.attrib["height"]))


def test_open_flag_calls_webbrowser(tmp_path, monkeypatch):
    opened: list[str] = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url) or True)
    out = tmp_path / "open.svg"
    assert main(["models:TinyCNN", "-s", "3,32,32", "-o", str(out), "--open"]) == 0
    assert opened == [out.resolve().as_uri()]


@pytest.mark.parametrize(
    "args",
    [
        ["modelsTinyCNN", "-s", "3,32,32"],
        [":TinyCNN", "-s", "3,32,32"],
        ["models:", "-s", "3,32,32"],
        ["does/not/exist.py:Net", "-s", "3,32,32"],
        ["models:DoesNotExist", "-s", "3,32,32"],
        ["models:TinyCNN", "-s", "invalid"],
        ["models:TinyCNN", "-s", "3,0,32"],
        ["models:TinyCNN", "-s=-3,32,32"],
        ["models:TinyCNN", "-s", "3,-32,32"],
        ["models:TinyCNN", "-s", "3,32x32"],
        ["models:TinyCNN", "-s", "3,32,32", "-o", "out.jpg"],
        ["models:TinyCNN", "-s", "5,32,32"],
    ],
)
def test_error_cases_exit_code_2(tmp_path, monkeypatch, capsys, args):
    monkeypatch.chdir(tmp_path)
    code = main(args)
    assert code == 2
    assert capsys.readouterr().err.strip()


def test_non_module_symbol_exits_2(tmp_path, capsys):
    bad_file = tmp_path / "bad_mod.py"
    bad_file.write_text("VALUE = 42\ndef factory():\n    return 'not a module'\n", encoding="utf-8")

    assert main([f"{bad_file}:VALUE", "-s", "3,8,8"]) == 2
    assert capsys.readouterr().err.strip()

    assert main([f"{bad_file}:factory", "-s", "3,8,8"]) == 2
    assert capsys.readouterr().err.strip()
