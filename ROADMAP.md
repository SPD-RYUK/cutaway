# Roadmap

This roadmap tracks planned directions for cutaway. Items are ordered roughly by priority and do
not carry fixed release dates—feedback and pull requests are welcome via
[GitHub Issues](https://github.com/SPD-RYUK/cutaway/issues).

## Near term (v0.1.0 release readiness)

- **PyPI publication:** Publish `cutaway` to PyPI via GitHub Actions Trusted Publishing (OIDC) so
  users can run `pip install cutaway` / `uv add cutaway` directly.
- **Stable public API review:** Finalize the `draw()`, `Figure`, and `TraceError` signatures and
  tag `v0.1.0`.
- **Expanded CNN test matrix:** Broaden automated regression coverage across additional
  `torchvision` and `timm`-style CNN architectures (e.g., EfficientNet, RegNet, ShuffleNet).

## Mid term

- **Optional CLI entry point:** Provide a lightweight command-line interface for exporting models
  defined in Python modules without boilerplate scripts.
- **Configurable styling and themes:** Expose clean options for color palettes (including paper
  monochrome and dark-slide presets), font families, and PNG export scale (`zoom`).
- **Multi-input and richer branching:** Support models with multiple inputs and improve layout
  readability for dense or deeply branched architectures (such as DenseNet or FPN-style necks).
- **Improved `einsum` and custom-op axis tracking:** Handle channel propagation through common
  `torch.einsum` patterns so custom convolutional blocks keep accurate channel counts.

## Longer term / exploratory

- **Interactive HTML / SVG inspection:** Optional hover tooltips showing full module paths, kernel
  sizes, strides, and parameter counts while preserving clean static print exports.
- **Selective sub-module / depth control:** Allow expanding or collapsing specific stages by name
  for very deep architectures.

## Non-goals (for now)

- **General transformer / LLM block diagrams:** cutaway is designed around spatial tensor
  dimensions (`channels × height × width`). Sequence-centric transformer diagrams require a
  different visual grammar and are outside current scope.
