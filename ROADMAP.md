# Roadmap

This roadmap tracks planned directions for cutaway. Items are ordered roughly by priority and do
not carry fixed release dates—feedback and pull requests are welcome via
[GitHub Issues](https://github.com/SPD-RYUK/cutaway/issues).

## Near term

- **Selective sub-module / depth control:** Allow expanding or collapsing specific stages by name
  for very deep architectures.

## Mid term

- **Multi-input and richer branching:** Support models with multiple inputs and improve layout
  readability for dense or deeply branched architectures (such as DenseNet or FPN-style necks).
- **Improved `einsum` and custom-op axis tracking:** Handle channel propagation through common
  `torch.einsum` patterns so custom convolutional blocks keep accurate channel counts.

## Longer term / exploratory

- **Additional typography and layout tuning:** Expose customizable font families and fine-grained
  spacing/projection controls without sacrificing SVG/PDF/TikZ parity.

## Non-goals (for now)

- **General transformer / LLM block diagrams:** cutaway is designed around spatial tensor
  dimensions (`channels × height × width`). Sequence-centric transformer diagrams require a
  different visual grammar and are outside current scope.
