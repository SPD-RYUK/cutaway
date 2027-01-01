# Changelog

All notable changes to cutaway are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2027-01-01

### Added

- PyTorch forward-pass tracer (`cutaway.trace`) combining module hooks, `TorchFunctionMode`, and
  dimension-axis tracking (`cutaway.axes`) without mutating model state or buffers.
- Graph grouping (`cutaway.group`) to fold normalizations, activations, dropouts, and reshapes;
  detect main paths vs. skip/squeeze-and-excite shortcuts; group stages; and collapse consecutive
  identical composite blocks (`×N`).
- Log-scale 3D cabinet-projection layout (`cutaway.layout`) and shared vector drawing IR
  (`cutaway.drawing`, `cutaway.style`) with grayscale-distinguishable layer colors.
- SVG, 2× PNG (`resvg-py` with font availability guard), and standalone LaTeX/TikZ (`cutaway.tikz`)
  exporters via `cutaway.draw()` and `Figure.save()`, plus inline Jupyter display (`_repr_svg_`).
- Reference gallery (`gallery/figures/`) for VGG-16, ResNet-18, ResNet-50, and U-Net, plus an
  animated ResNet-18 hero demo video (`gallery/media/demo.mp4`) generated from
  cutaway's own layout data.
- PEP 561 `py.typed` marker for downstream type checking.
- CI workflows for Python 3.11–3.13 tests, `ruff`, `ty`, package build verification, `pdflatex`
  TikZ compilation, CodeQL scanning, Dependabot (`uv` and `github-actions`), and tag-driven GitHub
  Releases.
- Open-source community and governance documentation (`ARCHITECTURE.md`, `CONTRIBUTING.md`,
  `CODE_OF_CONDUCT.md`, `SECURITY.md`, `SUPPORT.md`, `MAINTAINERS.md`, `ROADMAP.md`,
  `CITATION.cff`, and `.github/` templates).

### Fixed

- Handle channel-last models (such as ConvNeXt), shape-changing shortcuts, multiple sequential
  activations on a single block, wrapped stage names, and batch-less convolution inputs with
  actionable `TraceError` messages.
- Escape LaTeX-unsafe characters (`×`, `→`, `_`, `%`, etc.) in TikZ output and prevent colliding
  unknown-layer and shortcut labels.

[Unreleased]: https://github.com/SPD-RYUK/cutaway/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/SPD-RYUK/cutaway/releases/tag/v0.1.0
