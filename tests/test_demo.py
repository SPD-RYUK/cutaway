import xml.etree.ElementTree as ET

from demo import DemoNet, code_scene

from cutaway.group import group
from cutaway.trace import trace

SVG = "{http://www.w3.org/2000/svg}"


def texts(frame):
    return ["".join(t.itertext()) for t in ET.fromstring(frame).iter(f"{SVG}text")]


def test_the_demo_video_draws_the_network_line_by_line():
    blocks = group(trace(DemoNet(), (3, 128, 128))).blocks
    first, *_, last = code_scene()
    assert "64" not in texts(first)  # only the input has appeared
    # Every block's channel count is on screen once the last line has run.
    assert all(str(b.channels) in texts(last) for b in blocks if b.kind != "add")
    assert "return self.head(x)" in "".join(texts(last))
