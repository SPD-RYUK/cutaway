import functools
import itertools
import struct
import xml.etree.ElementTree as ET

import pytest
import resvg_py
from models import FunctionalRelu, Residual, TinyCNN, TinyUNet, Towers, TwoHeads
from torch import nn
from torchvision.models import inception_v3, resnet18, vgg16

from cutaway import draw
from cutaway.drawing import Circle, Label, Line, compose
from cutaway.group import group
from cutaway.layout import layout
from cutaway.style import FILL, INK, relative_luminance
from cutaway.trace import trace

SVG = "{http://www.w3.org/2000/svg}"


def texts_of(svg):
    return [t.text or "" for t in ET.fromstring(svg).iter(f"{SVG}text")]


def text_elements(root):
    """(element, its text) for every label."""
    return [(t, t.text or "") for t in root.iter(f"{SVG}text")]


@pytest.fixture(scope="module")
def resnet_figure():
    return draw(resnet18(), (3, 224, 224))


def test_svg_shows_the_models_channel_counts():
    model = TinyCNN()
    texts = texts_of(draw(model, (3, 32, 32)).svg)
    for conv in (model.conv1, model.conv2):
        assert str(conv.out_channels) in texts
    assert "32" in texts  # the image size, written along a depth edge


def test_colors_differ_in_grayscale():
    lums = sorted(relative_luminance(c) for c in set(FILL.values()))
    assert all(b - a >= 0.07 for a, b in itertools.pairwise(lums))


def test_unknown_layer_is_a_labeled_box():
    model = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.PixelShuffle(2))
    assert "PixelShuffle" in texts_of(draw(model, (3, 8, 8)).svg)


def test_repeats_stages_and_shortcut_labels_are_written(resnet_figure):
    texts = texts_of(resnet_figure.svg)
    assert texts.count("×2") == 1  # layer1's two identical blocks, marked once
    assert "1×1 conv, 128" in texts
    assert "layer1" in texts


def test_legend_names_only_what_is_in_the_figure():
    texts = texts_of(draw(TinyCNN(), (3, 32, 32)).svg)
    assert {"convolution", "pooling", "fully connected", "ReLU"} <= set(texts)
    assert "transposed convolution" not in texts


def test_title_is_shown_as_written():
    svg = draw(TinyCNN(), (3, 32, 32), title="A <tiny> & simple CNN").svg
    assert "A <tiny> & simple CNN" in texts_of(svg)


@pytest.mark.parametrize(
    ("model", "size"), [(TinyCNN, (3, 32, 32)), (TinyUNet, (1, 32, 32)), (vgg16, (3, 224, 224))]
)
def test_all_text_is_inside_the_page(model, size):
    root = ET.fromstring(draw(model(), size, title="A title").svg)
    width, height = float(root.attrib["width"]), float(root.attrib["height"])
    for element, content in text_elements(root):
        x, y = float(element.attrib["x"]), float(element.attrib["y"])
        # A centred label reaches about 2.5 units per character to each side.
        reach = 2.5 * len(content) if element.get("text-anchor") == "middle" else 0
        assert reach <= x <= width - reach and 0 < y < height, content


def test_save_by_suffix(tmp_path):
    fig = draw(TinyCNN(), (3, 32, 32))
    assert fig._repr_svg_() == fig.svg  # what a notebook shows
    assert fig.save(tmp_path / "a.png").read_bytes()[:4] == b"\x89PNG"
    assert fig.save(tmp_path / "a.svg").read_text().startswith("<svg")
    with pytest.raises(ValueError, match=r"\.svg|\.png"):
        fig.save(tmp_path / "a.jpg")


def test_png_is_twice_the_size_of_the_svg(tmp_path):
    fig = draw(TinyCNN(), (3, 32, 32))
    root = ET.fromstring(fig.svg)
    png = fig.save(tmp_path / "a.png").read_bytes()
    width, height = struct.unpack(">II", png[16:24])  # the PNG header
    assert (width, height) == (2 * int(root.attrib["width"]), 2 * int(root.attrib["height"]))


def test_png_is_refused_if_no_font_can_draw_the_text(tmp_path, monkeypatch):
    # Without fonts the converter leaves every number out and reports nothing.
    without_fonts = functools.partial(resvg_py.svg_to_bytes, skip_system_fonts=True)
    monkeypatch.setattr(resvg_py, "svg_to_bytes", without_fonts)
    fig = draw(TinyCNN(), (3, 32, 32))
    with pytest.raises(RuntimeError, match="font"):
        fig.save(tmp_path / "a.png")
    assert not (tmp_path / "a.png").exists()


def test_names_of_unknown_layers_do_not_collide():
    model = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.PixelShuffle(2), nn.PixelUnshuffle(2), nn.PixelShuffle(2)
    )
    root = ET.fromstring(draw(model, (3, 8, 8)).svg)
    names = sorted(
        (float(element.attrib["x"]), 2.5 * len(content))
        for element, content in text_elements(root)
        if content.startswith("Pixel")
    )
    assert len(names) == 3
    assert all(x1 + half1 < x2 - half2 for (x1, half1), (x2, half2) in itertools.pairwise(names))


def test_an_activation_has_one_name_however_it_is_called():
    model = nn.Sequential(nn.Conv2d(3, 8, 3), nn.ReLU(), FunctionalRelu())
    texts = texts_of(draw(model, (3, 8, 8)).svg)
    assert "ReLU" in texts and not any("relu" in t for t in texts)


def test_the_number_under_each_box_is_its_channel_count(resnet_figure):
    d = group(trace(resnet18(), (3, 224, 224)))
    under_boxes = [
        content
        for element, content in text_elements(ET.fromstring(resnet_figure.svg))
        if element.get("font-size") == "11" and element.get("text-anchor") == "middle"
    ]
    assert under_boxes == [str(b.channels) for b in d.blocks if b.kind not in ("add", "multiply")]


def shortcut_labels(root):
    """(element, text) of the labels written on shortcuts."""
    return [
        (element, content)
        for element, content in text_elements(root)
        if element.get("font-size") == "10.5" and " " in content
    ]


def test_a_long_shortcut_gets_a_short_label_that_stays_on_the_page():
    root = ET.fromstring(draw(Towers(), (3, 8, 8)).svg)
    width = float(root.attrib["width"])
    (label,) = shortcut_labels(root)
    x, half = float(label[0].attrib["x"]), 2.75 * len(label[1])
    assert len(label[1]) <= 48 and half <= x <= width - half, label[1]


def test_shortcut_labels_do_not_overlap():
    figure = draw(inception_v3(weights=None, init_weights=True), (3, 299, 299))
    labels = [
        (float(e.attrib["y"]), float(e.attrib["x"]), 2.75 * len(c), c)
        for e, c in shortcut_labels(ET.fromstring(figure.svg))
    ]
    for (y1, x1, half1, a), (y2, x2, half2, b) in itertools.combinations(labels, 2):
        assert y1 != y2 or abs(x1 - x2) >= half1 + half2, (a, b)


def test_an_activation_after_an_add_is_marked_on_its_circle():
    d = group(trace(Residual(), (3, 16, 16)))
    assert d.blocks[-1].kind == "add" and d.blocks[-1].activation == "ReLU"
    shapes = compose(d, layout(d)).shapes
    assert [s for s in shapes if isinstance(s, Circle) and s.outline == FILL["act"]]


def test_every_activation_of_a_block_is_written():
    model = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Softmax(dim=1))
    texts = texts_of(draw(model, (4,)).svg)
    assert "ReLU + Softmax" in texts  # under the block
    assert "ReLU / Softmax" in texts  # in the legend


def test_printing_a_figure_is_short():
    text = repr(draw(TinyCNN(), (3, 32, 32)))
    assert len(text) < 100 and "save" in text


def test_the_outputs_warning_points_at_the_callers_line():
    with pytest.warns(UserWarning, match="output") as caught:
        draw(TwoHeads(), (3, 8, 8))
    assert caught[0].filename == __file__


def test_repeat_brackets_stay_below_the_text_under_the_blocks():
    def block():
        return nn.Sequential(nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(), nn.Softmax2d())

    d = group(trace(nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), block(), block()), (3, 8, 8)))
    shapes = compose(d, layout(d)).shapes
    (bracket,) = [
        s for s in shapes if isinstance(s, Line) and len(s.points) == 4 and s.color == INK
    ]
    lowest_text = max(s.at[1] for s in shapes if isinstance(s, Label) and " + " in s.content)
    assert min(y for _, y in bracket.points) > lowest_text + 3
