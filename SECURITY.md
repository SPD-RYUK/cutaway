# Security Policy

## Supported versions

| Version | Supported |
| --- | --- |
| `0.1.x` / `main` | Yes |

## Reporting a vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately through GitHub Security Advisories:

- [Open a private security advisory](https://github.com/SPD-RYUK/cutaway/security/advisories/new)

Include as much of the following as you can:

- A description of the vulnerability and its potential impact
- Minimal reproduction steps (for example, a small PyTorch model or `draw()` call)
- The Python, PyTorch, and cutaway versions affected

We aim to acknowledge reports within 72 hours and provide an initial assessment or remediation
plan within 7 days. Once a fix is ready, we will coordinate disclosure and credit reporters unless
anonymity is requested.

## Security model and scope

Keep the following boundaries in mind when using cutaway:

- **Tracing executes model code.** `cutaway.draw()` runs one forward pass (`model(blank)`) on the
  PyTorch `nn.Module` you pass in. Only trace trusted models and trusted weights—loading or
  running untrusted PyTorch models can execute arbitrary Python code.
- **Output escaping.** `svg.py` escapes XML text content via `xml.sax.saxutils.escape`, and
  `tikz.py` escapes LaTeX special characters (`\`, `&`, `%`, `$`, `#`, `_`, `{`, `}`, `~`, `^`) in
  titles and layer labels. Bypasses that allow SVG/XSS injection or LaTeX command injection through
  titles, module names, or layer labels are in scope for security reports.
- **File writes.** `Figure.save(path)` writes directly to the caller-supplied path with `.svg`,
  `.png`, or `.tex` validation. Callers exposing cutaway in a web service should validate and
  constrain output paths before calling `save()`.

## Supply chain hygiene

- CI and release workflows pin third-party GitHub Actions to full commit SHAs and declare minimal
  `GITHUB_TOKEN` permissions.
- Development and CI environments install pinned dependencies from `uv.lock` via
  `uv sync --locked`.
- Avoid committing secrets, tokens, or private model weights; enable GitHub secret scanning and
  push protection in repository settings.
