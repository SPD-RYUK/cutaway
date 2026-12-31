import json

from torchvision.models import resnet18
from video.export import export

from cutaway.group import group
from cutaway.trace import trace


def test_the_video_is_given_cutaways_own_numbers(tmp_path):
    export(tmp_path)
    source = (tmp_path / "data.ts").read_text(encoding="utf-8")
    data = json.loads(source.removeprefix("export default ").rstrip(";\n"))
    blocks = group(trace(resnet18(), (3, 224, 224))).blocks

    # The video writes each box's channel count under it, so these must be cutaway's.
    assert [(b["kind"], b["channels"]) for b in data["blocks"]] == [
        (b.kind, b.channels) for b in blocks
    ]
    assert (tmp_path / "figure.png").read_bytes()[:4] == b"\x89PNG"
    assert (tmp_path / "shell-front.png").read_bytes()[:4] == b"\x89PNG"
    for name in ("scene.tsx", "audio.ts", "textures.ts", "brief.md"):
        assert (tmp_path / name).exists()
    assert (tmp_path / "fonts.ts").read_text(encoding="utf-8").endswith("];\n")
