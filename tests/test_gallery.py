from build import build


def test_gallery_links_every_figure(tmp_path):
    build(tmp_path)
    index = (tmp_path / "index.html").read_text(encoding="utf-8")
    for name in ("vgg16", "resnet18", "resnet50", "unet"):
        for suffix in ("svg", "png", "tex"):
            assert (tmp_path / f"{name}.{suffix}").stat().st_size > 0
            assert f"{name}.{suffix}" in index
