import re
import xml.etree.ElementTree as ET

import pytest
from models import TinyCNN, TinyUNet
from models_extra import AudioCNN1D, UNet3D
from torchvision.models import resnet18

from cutaway import draw
from cutaway.style import THEMES


def _assert_valid_pdf(data: bytes) -> None:
    assert data.startswith(b"%PDF-1.4\n")
    assert data.rstrip().endswith(b"%%EOF")
    assert b"/MediaBox" in data
    assert b"/Helvetica" in data

    startxref_match = re.search(rb"startxref\s+(\d+)\s+%%EOF\s*$", data)
    assert startxref_match, "missing startxref footer"
    xref_pos = int(startxref_match.group(1))
    assert data[xref_pos : xref_pos + 4] == b"xref"

    lines = data[xref_pos:].splitlines()
    first_id, count = map(int, lines[1].split())
    assert first_id == 0
    entries = lines[2 : 2 + count]
    assert len(entries) == count
    for obj_num, entry in enumerate(entries):
        parts = entry.split()
        assert len(parts) == 3
        offset, _gen, kind = int(parts[0]), int(parts[1]), parts[2]
        if kind == b"n":
            header = f"{obj_num} 0 obj".encode("ascii")
            assert data[offset : offset + len(header)] == header, (
                f"xref entry {obj_num} points to {data[offset : offset + 16]!r}, "
                f"expected {header!r}"
            )


@pytest.mark.parametrize(
    ("model", "size"),
    [
        (TinyCNN, (3, 32, 32)),
        (TinyUNet, (1, 32, 32)),
        (resnet18, (3, 224, 224)),
        (UNet3D, (1, 16, 32, 32)),
        (AudioCNN1D, (1, 1024)),
    ],
)
def test_pdf_structure_and_xref_offsets(model, size):
    fig = draw(model(), size, title=model.__name__)
    _assert_valid_pdf(fig.pdf)


def test_save_writes_identical_pdf_bytes(tmp_path):
    fig = draw(TinyCNN(), (3, 32, 32))
    out = fig.save(tmp_path / "a.pdf")
    assert out.read_bytes() == fig.pdf


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_pdf_theme_and_transparent(theme):
    opaque = draw(TinyCNN(), (3, 32, 32), theme=theme)
    clear = draw(TinyCNN(), (3, 32, 32), theme=theme, transparent=True)
    _assert_valid_pdf(opaque.pdf)
    _assert_valid_pdf(clear.pdf)

    root = ET.fromstring(opaque.svg)
    width = float(root.attrib["width"])
    height = float(root.attrib["height"])
    bg = THEMES[theme].background
    bg_rgb = " ".join(f"{int(bg[i : i + 2], 16) / 255:.4f}" for i in (1, 3, 5))
    page_fill = (
        f"{bg_rgb} rg\n"
        f"0.00 {height:.2f} m\n"
        f"{width:.2f} {height:.2f} l\n"
        f"{width:.2f} 0.00 l\n"
        "0.00 0.00 l\n"
        "h\n"
        "f"
    ).encode("ascii")
    assert page_fill in opaque.pdf
    assert page_fill not in clear.pdf


def test_pdf_show_kernels():
    fig = draw(resnet18(), (3, 224, 224), show_kernels=True)
    _assert_valid_pdf(fig.pdf)
    assert rb"(3\3273) Tj" in fig.pdf
    assert rb"(7\3277 /2) Tj" in fig.pdf
