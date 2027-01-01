# Contributing to cutaway

Thanks for your interest in improving cutaway. Contributions are welcome—from bug reports and
test models to layout fixes, new PyTorch layer mappings, and documentation updates.

## Prerequisites

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/) for dependency management and running checks
- Optional: `pdflatex` with `texlive-latex-extra`, `texlive-pictures`, and `lmodern` if you want
  to compile TikZ outputs locally (the TikZ compilation test skips automatically if `pdflatex` is
  not installed)

## Local setup

```bash
git clone https://github.com/SPD-RYUK/cutaway.git
cd cutaway
uv sync --locked
```

On Linux, `pyproject.toml` installs the smaller CPU-only builds of PyTorch and torchvision for
development and CI. You do not need a GPU.

## Running checks

Run the same checks that CI runs before opening a pull request:

```bash
uv run pytest
uv run ruff check
uv run ruff format --check
uv run ty check
```

To verify packaging (source distribution and wheel):

```bash
uv build
```

If you have `pdflatex` installed, run the TikZ compilation test and compile the gallery `.tex`
figures:

```bash
uv run pytest -rs tests/test_tikz.py
(cd gallery/figures && for f in *.tex; do pdflatex -halt-on-error -interaction=nonstopmode -output-directory=/tmp "$f"; done)
```

## Project structure

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full pipeline diagram and module invariants.

```text
src/cutaway/      Core package (trace -> group -> layout -> drawing -> svg/tikz/figure)
tests/            Pytest suite and synthetic test models (tests/models.py)
gallery/          Gallery generator (build.py), reference figures (figures/), and demo video (video/)
.github/          CI/CD workflows, Dependabot config, and issue/PR templates
```

Key design rules to keep in mind:

- **Only `src/cutaway/trace.py` imports `torch`.** Keep grouping, layout, and rendering free of
  PyTorch imports so they stay fast and easy to test directly.
- **Never mutate the user's model.** `trace()` runs in eval mode without gradients and restores
  every module's `training` flag and buffers in a `finally` block.
- **Keep SVG and TikZ in sync.** Both `svg.py` and `tikz.py` render the shared `Drawing` shape
  list built by `drawing.py`.
- **Preserve grayscale readability.** Any palette changes in `style.py` must keep fills
  distinguishable in grayscale (enforced by `test_colors_differ_in_grayscale`).

## Rebuilding the gallery

If your change alters layout, labels, or visual styling, regenerate the reference figures and
check the visual diff:

```bash
uv run python gallery/build.py
```

This updates `gallery/figures/` (`.svg`, `.png`, `.tex`, and `index.html`) for VGG-16, ResNet-18,
ResNet-50, and U-Net.

## Writing tests

- Add small, deterministic PyTorch models to `tests/models.py` rather than downloading pretrained
  weights.
- Test each stage in its matching file (`test_trace.py`, `test_group.py`, `test_layout.py`,
  `test_figure.py`, `test_tikz.py`, `test_gallery.py`, `test_video.py`).
- When fixing a bug with a specific model or layer, add a minimal regression test that fails
  without your fix.

## Commit messages and pull requests

1. Create a branch from `main` for your change.
2. Follow [Conventional Commits](https://www.conventionalcommits.org/) for commit messages (for
   example `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `ci:`, `build:`, `chore:`).
3. Keep pull requests focused on one change and fill out the pull request template.
4. Make sure all CI checks pass before requesting review.

## Code of conduct

All contributors are expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md). For security
issues, see [SECURITY.md](SECURITY.md) instead of opening a public issue.
