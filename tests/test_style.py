import itertools

import pytest

from cutaway.style import (
    FILL,
    INK,
    LINE,
    OUTLINE,
    THEMES,
    Theme,
    get_theme,
    relative_luminance,
)


def _contrast_ratio(foreground: str, background: str) -> float:
    lighter, darker = sorted(
        (relative_luminance(foreground), relative_luminance(background)),
        reverse=True,
    )
    return (lighter + 0.05) / (darker + 0.05)


@pytest.mark.parametrize("name", ["light", "dark", "grayscale"])
def test_get_theme_returns_named_theme(name):
    theme = get_theme(name)
    assert isinstance(theme, Theme)
    assert theme == THEMES[name]
    assert theme.name == name


def test_get_theme_rejects_unknown_name():
    with pytest.raises(ValueError, match=r"light.*dark.*grayscale"):
        get_theme("neon")


def test_module_exports_match_light_theme():
    light = THEMES["light"]
    assert FILL == light.fill
    assert INK == light.ink
    assert OUTLINE == light.outline
    assert LINE == light.line


@pytest.mark.parametrize("name", ["light", "dark", "grayscale"])
def test_every_theme_defines_all_fill_kinds(name):
    assert set(THEMES[name].fill) == set(FILL)


@pytest.mark.parametrize("name", ["light", "dark", "grayscale"])
def test_theme_fills_differ_in_luminance(name):
    lums = sorted(relative_luminance(c) for c in set(THEMES[name].fill.values()))
    assert all(b - a >= 0.07 for a, b in itertools.pairwise(lums))


@pytest.mark.parametrize("name", ["light", "dark", "grayscale"])
def test_theme_ink_has_wcag_aa_contrast(name):
    theme = THEMES[name]
    assert _contrast_ratio(theme.ink, theme.background) >= 4.5
