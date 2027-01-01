import shutil
import subprocess
import xml.etree.ElementTree as ET

import pytest
from models import TinyCNN, TinyUNet
from torchvision.models import resnet18

from cutaway import draw
from cutaway.group import group
from cutaway.layout import layout
from cutaway.tikz import render_tikz
from cutaway.trace import trace


def test_tikz_has_one_shape_per_face():
    d = group(trace(TinyCNN(), (3, 32, 32)))
    scene = layout(d)
    tex = render_tikz(d, scene, title="a_b 50%")
    assert tex.startswith(r"\documentclass") and r"\begin{tikzpicture}" in tex
    boxes = [b for b in scene.boxes if d.blocks[b.block].kind not in ("add", "concat")]
    assert tex.count(r"\filldraw") >= 3 * len(boxes)
    assert tex.count("{") - tex.count(r"\{") == tex.count("}") - tex.count(r"\}")
    assert r"a\_b 50\%" in tex


def test_tikz_and_svg_show_the_same_labels():
    fig = draw(resnet18(), (3, 224, 224), title="ResNet-18")
    labels = list(ET.fromstring(fig.svg).iter("{http://www.w3.org/2000/svg}text"))
    assert fig.tikz.count(r"\node") == len(labels) > 30


def test_symbols_latex_cannot_read_are_rewritten():
    # pdflatex stops at a bare arrow, so shortcut labels must use math commands.
    tex = draw(resnet18(), (3, 224, 224)).tikz
    assert "×" not in tex and "→" not in tex
    assert r"1$\times$1 conv, 128" in tex


def test_save_writes_tex(tmp_path):
    fig = draw(TinyCNN(), (3, 32, 32))
    assert fig.save(tmp_path / "a.tex").read_text(encoding="utf-8") == fig.tikz


def test_tikz_snippet_is_embeddable(tmp_path):
    fig = draw(resnet18(), (3, 224, 224), title="ResNet-18")
    snippet = fig.tikz_snippet
    assert snippet == fig.save(tmp_path / "snippet.tex", standalone=False).read_text(
        encoding="utf-8"
    )
    assert r"\documentclass" not in snippet
    assert r"\begin{document}" not in snippet
    assert r"\end{document}" not in snippet
    assert r"\definecolor" in snippet
    assert r"\tikzset" in snippet
    assert r"\begin{tikzpicture}" in snippet and r"\end{tikzpicture}" in snippet
    assert snippet.count("{") - snippet.count(r"\{") == snippet.count("}") - snippet.count(r"\}")
    assert "×" not in snippet and "→" not in snippet


def test_tikz_dark_theme_and_transparent():
    dark_opaque = draw(TinyCNN(), (3, 32, 32), theme="dark").tikz
    dark_clear = draw(TinyCNN(), (3, 32, 32), theme="dark", transparent=True).tikz
    light_clear = draw(TinyCNN(), (3, 32, 32), theme="light", transparent=True).tikz

    assert "#0F1117" not in dark_opaque  # encoded as HTML{0F1117}
    assert r"\definecolor{c0F1117}{HTML}{0F1117}" in dark_opaque
    assert r"\fill[c0F1117] (0.0,0.0)" in dark_opaque

    assert r"\fill[c0F1117] (0.0,0.0)" not in dark_clear
    assert r"\fill[cFFFFFF] (0.0,0.0)" not in light_clear


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="no LaTeX")
def test_tikz_compiles(tmp_path):
    path = draw(TinyUNet(), (1, 32, 32)).save(tmp_path / "a.tex")
    subprocess.run(["pdflatex", "-halt-on-error", path.name], cwd=tmp_path, check=True)
    assert (tmp_path / "a.pdf").exists()
