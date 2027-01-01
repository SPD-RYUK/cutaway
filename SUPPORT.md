# Support

Need help drawing a model or debugging a diagram? Here is the fastest way to get an answer.

## Check the docs first

- [README.md](README.md) — installation, quick start, API reference, output formats, reading a
  diagram, known limits, and troubleshooting.
- [ARCHITECTURE.md](ARCHITECTURE.md) — how tracing, grouping, layout, and SVG/TikZ rendering
  work under the hood.
- [gallery/figures](gallery/figures) — reference SVG, PNG, and TikZ outputs for VGG-16, ResNet-18,
  ResNet-50, and U-Net.

## Asking questions and reporting problems

- **Questions, tips, or model showcases:** start a thread in
  [GitHub Discussions](https://github.com/SPD-RYUK/cutaway/discussions).

For bugs, unsupported models, or feature requests, open an issue on GitHub using the matching
template:

- **Bug or crash (`TraceError`, broken SVG/PNG, LaTeX compile error):** use the
  [Bug report](https://github.com/SPD-RYUK/cutaway/issues/new?template=bug_report.yml) form.
- **Unsupported PyTorch model or custom layer:** use the
  [Model or layer support](https://github.com/SPD-RYUK/cutaway/issues/new?template=model_support.yml)
  form.
- **Feature idea:** use the
  [Feature request](https://github.com/SPD-RYUK/cutaway/issues/new?template=feature_request.yml)
  form.

## What to include for fast help

When reporting a tracing or layout issue, a small self-contained snippet helps more than anything
else:

```python
import torch.nn as nn

from cutaway import draw


class Repro(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3, padding=1)

    def forward(self, x):
        return self.conv(x)


draw(Repro(), input_size=(3, 32, 32)).save("repro.svg")
```

Include:

1. Your `input_size` (without the batch dimension)
2. The full `TraceError` or traceback (if any)
3. Your Python, PyTorch, and cutaway versions (`python --version` and
   `python -c "import importlib.metadata as m, torch; print('torch:', torch.__version__, 'cutaway:', m.version('cutaway'))"`)

## Security issues

Do not post security vulnerabilities in public issues. Follow [SECURITY.md](SECURITY.md) to report
them privately.
