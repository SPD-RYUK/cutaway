from build import MODELS, build


def test_gallery_links_every_figure(tmp_path):
    build(tmp_path)
    index = (tmp_path / "index.html").read_text(encoding="utf-8")
    tex_files = sorted(p.name for p in tmp_path.glob("*.tex"))
    assert len(tex_files) == len(MODELS) == 11
    for name, *_ in MODELS:
        for filename in (
            f"{name}.svg",
            f"{name}-dark.svg",
            f"{name}.png",
            f"{name}.pdf",
            f"{name}.tex",
        ):
            assert (tmp_path / filename).stat().st_size > 0
            assert filename in index
        tex = (tmp_path / f"{name}.tex").read_text(encoding="utf-8")
        assert tex.startswith(r"\documentclass{standalone}")
        assert tex.count("{") - tex.count(r"\{") == tex.count("}") - tex.count(r"\}")
        assert "×" not in tex and "→" not in tex
