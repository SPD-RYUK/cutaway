"""Draw well-known networks and write a self-contained visual atlas.

    uv run python gallery/build.py            # writes gallery/figures/
    uv run python gallery/build.py some/dir   # writes somewhere else

torchvision is needed for the models. The weights are random: only shapes are drawn.
"""

import sys
from html import escape
from pathlib import Path
from string import Template

from models_extra import AudioCNN1D, UNet3D
from torchvision.models import (
    convnext_tiny,
    efficientnet_b0,
    googlenet,
    mobilenet_v3_large,
    regnet_y_400mf,
    resnet18,
    resnet50,
    vgg16,
)
from unet import UNet

from cutaway import draw

CATEGORIES = [
    ("all", "All"),
    ("classic", "Classic"),
    ("modern", "Modern Vision"),
    ("1d-3d", "1D & 3D"),
]

_CATEGORY_LABEL = dict(CATEGORIES)

# (slug, title, category, constructor, input_size, written_call, note)
MODELS = [
    (
        "vgg16",
        "VGG-16",
        "classic",
        vgg16,
        (3, 224, 224),
        "vgg16()",
        "A straight line of convolutions, halving the image five times.",
    ),
    (
        "resnet18",
        "ResNet-18",
        "classic",
        resnet18,
        (3, 224, 224),
        "resnet18()",
        "Shortcuts add each block's input back to its output.",
    ),
    (
        "resnet50",
        "ResNet-50",
        "classic",
        resnet50,
        (3, 224, 224),
        "resnet50()",
        "The deeper ResNet. Brackets mark blocks that repeat.",
    ),
    (
        "unet",
        "U-Net",
        "classic",
        UNet,
        (1, 256, 256),
        "UNet()",
        "Shrinks the image, then grows it back, joining features from the way down at each level.",
    ),
    (
        "convnext_tiny",
        "ConvNeXt-Tiny",
        "modern",
        convnext_tiny,
        (3, 224, 224),
        "convnext_tiny()",
        "Modernized ResNet with 7×7 depthwise convolutions and inverted bottlenecks.",
    ),
    (
        "mobilenet_v3_large",
        "MobileNetV3-Large",
        "modern",
        mobilenet_v3_large,
        (3, 224, 224),
        "mobilenet_v3_large()",
        "Inverted residual blocks with squeeze-and-excitation tuned for mobile compute.",
    ),
    (
        "efficientnet_b0",
        "EfficientNet-B0",
        "modern",
        efficientnet_b0,
        (3, 224, 224),
        "efficientnet_b0()",
        "Compound-scaled MBConv backbone with squeeze-and-excitation gates.",
    ),
    (
        "googlenet",
        "GoogLeNet",
        "modern",
        lambda: googlenet(weights=None, aux_logits=False, init_weights=True),
        (3, 224, 224),
        "googlenet(weights=None, aux_logits=False, init_weights=True)",
        "Parallel Inception branches merged by channel concatenation at each stage.",
    ),
    (
        "regnet_y_400mf",
        "RegNetY-400MF",
        "modern",
        regnet_y_400mf,
        (3, 224, 224),
        "regnet_y_400mf()",
        "Regularized grouped-convolution stages with squeeze-and-excitation blocks.",
    ),
    (
        "unet3d",
        "3D U-Net",
        "1d-3d",
        UNet3D,
        (1, 16, 32, 32),
        "UNet3D()",
        "Volumetric encoder-decoder with 3D convolutions and skip connections for scans or video.",
    ),
    (
        "audio_cnn_1d",
        "Audio CNN 1D",
        "1d-3d",
        AudioCNN1D,
        (1, 1024),
        "AudioCNN1D()",
        "Residual 1D convolutional stack for waveforms and time-series signals.",
    ),
]

_SECTION = Template(
    """<section class="card" id="$name" data-category="$category" data-search="$search">
  <div class="card-head">
    <div class="card-title-row">
      <h2>$title</h2>
      <span class="badge">$category_label</span>
      <span class="shape-pill">$size_label</span>
    </div>
    <p class="card-note">$note</p>
  </div>
  <div class="snippet-row">
    <pre><code>$snippet</code></pre>
    <button type="button" class="btn copy-btn" data-copy="$snippet_attr">Copy</button>
  </div>
  <div class="figure-wrap">
    <a class="figure-link" href="$name.svg" data-light="$name.svg" data-dark="$name-dark.svg"
       title="Open interactive SVG to explore layer hover tooltips">
      <img class="diagram" src="$name.svg" data-light="$name.svg" data-dark="$name-dark.svg"
           alt="3D diagram of $title" loading="lazy">
    </a>
  </div>
  <div class="card-foot">
    <div class="files">
      <a href="$name.svg">SVG</a>
      <a href="$name-dark.svg">Dark SVG</a>
      <a href="$name.png">PNG</a>
      <a href="$name.pdf">PDF</a>
      <a href="$name.tex">LaTeX (TikZ)</a>
    </div>
    <span class="tooltip-hint">Click diagram for interactive SVG hover tooltips</span>
  </div>
</section>
"""
)

_PAGE = Template(
    """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>cutaway — Visual Atlas of PyTorch CNNs</title>
<style>
  :root {
    --bg: #f6f7f9;
    --surface: #ffffff;
    --surface-subtle: #f1f3f6;
    --text: #181c24;
    --text-muted: #566070;
    --border: #dfe4ec;
    --border-strong: #c7d0dd;
    --accent: #c96a16;
    --accent-soft: #fff2e2;
    --code-bg: #f3f5f8;
    --shadow: 0 1px 3px rgba(16, 24, 40, 0.05), 0 8px 24px rgba(16, 24, 40, 0.04);
  }
  :root[data-theme="dark"] {
    --bg: #0f1117;
    --surface: #161a23;
    --surface-subtle: #1d222e;
    --text: #e6edf3;
    --text-muted: #98a2b3;
    --border: #262d3d;
    --border-strong: #374157;
    --accent: #f5b64c;
    --accent-soft: rgba(245, 182, 76, 0.14);
    --code-bg: #10141c;
    --shadow: 0 1px 3px rgba(0, 0, 0, 0.35), 0 10px 28px rgba(0, 0, 0, 0.28);
  }
  * { box-sizing: border-box; }
  html { color-scheme: light; }
  html[data-theme="dark"] { color-scheme: dark; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font: 15px/1.55 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .container {
    max-width: 82rem;
    margin: 0 auto;
    padding: 2.25rem 1.25rem 4rem;
  }
  header {
    display: flex;
    flex-direction: column;
    gap: 1.15rem;
    padding-bottom: 1.5rem;
    border-bottom: 1px solid var(--border);
  }
  .eyebrow {
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--accent);
    margin: 0;
  }
  h1 {
    margin: 0.2rem 0 0.4rem;
    font-size: clamp(1.85rem, 3.2vw, 2.5rem);
    letter-spacing: -0.025em;
    line-height: 1.12;
  }
  .lead {
    margin: 0;
    max-width: 52rem;
    color: var(--text-muted);
    font-size: 1rem;
  }
  .hero-actions {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.65rem;
  }
  .install-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.55rem;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 0.28rem 0.35rem 0.28rem 0.85rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.84rem;
  }
  .ext-link {
    display: inline-flex;
    align-items: center;
    padding: 0.42rem 0.85rem;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    text-decoration: none;
    font-size: 0.86rem;
    font-weight: 500;
  }
  .ext-link:hover { border-color: var(--border-strong); background: var(--surface-subtle); }
  .toolbar {
    position: sticky;
    top: 0;
    z-index: 10;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    padding: 0.9rem 0;
    margin: 0.75rem 0 1.25rem;
    background: color-mix(in srgb, var(--bg) 92%, transparent);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
  }
  .filters {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
  }
  .btn, .pill {
    appearance: none;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    border-radius: 999px;
    padding: 0.38rem 0.8rem;
    font: inherit;
    font-size: 0.83rem;
    font-weight: 500;
    cursor: pointer;
    transition: border-color 120ms ease, background 120ms ease, color 120ms ease;
  }
  .btn:hover, .pill:hover { border-color: var(--border-strong); background: var(--surface-subtle); }
  .pill[aria-pressed="true"], .zoom-btn[aria-pressed="true"] {
    background: var(--accent-soft);
    border-color: var(--accent);
    color: var(--accent);
  }
  .count {
    font-variant-numeric: tabular-nums;
    opacity: 0.75;
    margin-left: 0.25rem;
  }
  .search {
    min-width: 12.5rem;
    padding: 0.4rem 0.8rem;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    font: inherit;
    font-size: 0.86rem;
  }
  .search:focus {
    outline: 2px solid var(--accent-soft);
    border-color: var(--accent);
  }
  .segmented {
    display: inline-flex;
    border: 1px solid var(--border);
    border-radius: 999px;
    overflow: hidden;
    background: var(--surface);
  }
  .segmented .zoom-btn {
    border: 0;
    border-radius: 0;
    padding: 0.38rem 0.7rem;
    border-right: 1px solid var(--border);
  }
  .segmented .zoom-btn:last-child { border-right: 0; }
  main {
    display: flex;
    flex-direction: column;
    gap: 1.5rem;
  }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    box-shadow: var(--shadow);
  }
  .card[hidden] { display: none; }
  .card-title-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.55rem;
  }
  h2 {
    margin: 0;
    font-size: 1.25rem;
    letter-spacing: -0.015em;
  }
  .badge, .shape-pill {
    font-size: 0.74rem;
    font-weight: 600;
    padding: 0.16rem 0.55rem;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--surface-subtle);
    color: var(--text-muted);
  }
  .shape-pill {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-weight: 500;
  }
  .card-note {
    margin: 0.35rem 0 0;
    color: var(--text-muted);
    font-size: 0.94rem;
  }
  .snippet-row {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin: 0.85rem 0;
  }
  pre {
    flex: 1;
    margin: 0;
    background: var(--code-bg);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 0.5rem 0.8rem;
    overflow-x: auto;
    font: 0.83rem/1.45 ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  .copy-btn { flex-shrink: 0; border-radius: 8px; padding: 0.34rem 0.7rem; }
  .copy-btn.copied { border-color: var(--accent); color: var(--accent); }
  .figure-wrap {
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.5rem;
    background: var(--bg);
  }
  :root[data-theme="light"] .figure-wrap { background: #ffffff; }
  :root[data-theme="dark"] .figure-wrap { background: #0f1117; }
  .figure-link { display: inline-block; min-width: 100%; }
  .diagram { display: block; height: auto; }
  body[data-zoom="fit"] .diagram { max-width: 100%; width: auto; }
  body[data-zoom="100"] .diagram { max-width: none; width: auto; }
  body[data-zoom="150"] .diagram { max-width: none; }
  .card-foot {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.65rem;
    margin-top: 0.75rem;
    font-size: 0.86rem;
  }
  .files {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem 0.9rem;
  }
  .files a {
    color: var(--accent);
    text-decoration: none;
    font-weight: 500;
  }
  .files a:hover { text-decoration: underline; }
  .tooltip-hint {
    color: var(--text-muted);
    font-size: 0.8rem;
  }
  .empty {
    text-align: center;
    padding: 2.5rem 1rem;
    color: var(--text-muted);
    border: 1px dashed var(--border);
    border-radius: 12px;
  }
  .empty[hidden] { display: none; }
</style>
<script>
(function () {
  var saved = null;
  try { saved = localStorage.getItem("cutaway-theme"); } catch (e) {}
  var dark = saved ? saved === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.setAttribute("data-theme", dark ? "dark" : "light");
})();
</script>
</head>
<body data-zoom="fit">
<div class="container">
  <header>
    <div>
      <p class="eyebrow">cutaway gallery</p>
      <h1>Visual Atlas of PyTorch CNNs</h1>
      <p class="lead">
        Each diagram below was generated from one line of Python by running the model once and
        measuring every tensor shape. Open any diagram's SVG file directly to inspect native
        <code>&lt;title&gt;</code> hover tooltips with module names, kernels, and folded ops.
      </p>
    </div>
    <div class="hero-actions">
      <div class="install-chip">
        <code>pip install cutaway</code>
        <button type="button" class="btn copy-btn" data-copy="pip install cutaway">Copy</button>
      </div>
      <a class="ext-link" href="https://github.com/SPD-RYUK/cutaway">GitHub</a>
      <a class="ext-link" href="https://pypi.org/project/cutaway/">PyPI</a>
    </div>
  </header>

  <nav class="toolbar" aria-label="Gallery controls">
    <div class="filters" role="group" aria-label="Filter by category">
      $filters
    </div>
    <div class="controls">
      <input id="search" class="search" type="search" placeholder="Search architectures..."
             aria-label="Search architectures">
      <div class="segmented" role="group" aria-label="Diagram zoom">
        <button type="button" class="btn zoom-btn" data-zoom="fit" aria-pressed="true">Fit</button>
        <button type="button" class="btn zoom-btn" data-zoom="100"
                aria-pressed="false">100%</button>
        <button type="button" class="btn zoom-btn" data-zoom="150"
                aria-pressed="false">150%</button>
      </div>
      <button type="button" id="theme-toggle" class="btn" aria-label="Toggle color theme">
        Dark mode
      </button>
    </div>
  </nav>

  <main id="atlas">
    $sections
    <p id="empty" class="empty" hidden>No architectures match your filter.</p>
  </main>
</div>

<script>
(function () {
  var root = document.documentElement;
  var body = document.body;
  var toggle = document.getElementById("theme-toggle");
  var search = document.getElementById("search");
  var cards = Array.prototype.slice.call(document.querySelectorAll(".card"));
  var filterBtns = Array.prototype.slice.call(document.querySelectorAll(".pill"));
  var zoomBtns = Array.prototype.slice.call(document.querySelectorAll(".zoom-btn"));
  var empty = document.getElementById("empty");
  var activeCategory = "all";

  function applyTheme(theme) {
    root.setAttribute("data-theme", theme);
    toggle.textContent = theme === "dark" ? "Light mode" : "Dark mode";
    document.querySelectorAll(".diagram").forEach(function (img) {
      img.setAttribute("src", img.getAttribute(theme === "dark" ? "data-dark" : "data-light"));
    });
    document.querySelectorAll(".figure-link").forEach(function (link) {
      link.setAttribute("href", link.getAttribute(theme === "dark" ? "data-dark" : "data-light"));
    });
  }

  function applyZoom(mode) {
    body.setAttribute("data-zoom", mode);
    zoomBtns.forEach(function (btn) {
      btn.setAttribute("aria-pressed", btn.getAttribute("data-zoom") === mode ? "true" : "false");
    });
    document.querySelectorAll(".diagram").forEach(function (img) {
      if (mode === "150") {
        var nat = img.naturalWidth;
        if (nat > 0) {
          img.style.width = Math.round(nat * 1.5) + "px";
        }
      } else {
        img.style.width = "";
      }
    });
  }

  function applyFilters() {
    var query = (search.value || "").trim().toLowerCase();
    var shown = 0;
    cards.forEach(function (card) {
      var cat = card.getAttribute("data-category");
      var text = card.getAttribute("data-search") || "";
      var visible = (activeCategory === "all" || cat === activeCategory) &&
                    (!query || text.indexOf(query) !== -1);
      card.hidden = !visible;
      if (visible) shown += 1;
    });
    empty.hidden = shown > 0;
  }

  toggle.addEventListener("click", function () {
    var next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
    try { localStorage.setItem("cutaway-theme", next); } catch (e) {}
    applyTheme(next);
  });

  filterBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      activeCategory = btn.getAttribute("data-filter");
      filterBtns.forEach(function (other) {
        other.setAttribute("aria-pressed", other === btn ? "true" : "false");
      });
      applyFilters();
    });
  });

  search.addEventListener("input", applyFilters);

  zoomBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      applyZoom(btn.getAttribute("data-zoom"));
    });
  });

  document.querySelectorAll(".diagram").forEach(function (img) {
    img.addEventListener("load", function () {
      if (body.getAttribute("data-zoom") === "150" && img.naturalWidth > 0) {
        img.style.width = Math.round(img.naturalWidth * 1.5) + "px";
      }
    });
  });

  function copyText(text, btn) {
    function done() {
      var prev = btn.textContent;
      btn.textContent = "Copied";
      btn.classList.add("copied");
      setTimeout(function () {
        btn.textContent = prev;
        btn.classList.remove("copied");
      }, 1400);
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done, function () { fallback(); });
    } else {
      fallback();
    }
    function fallback() {
      var area = document.createElement("textarea");
      area.value = text;
      area.style.position = "fixed";
      area.style.opacity = "0";
      document.body.appendChild(area);
      area.select();
      try { document.execCommand("copy"); done(); } catch (e) {}
      document.body.removeChild(area);
    }
  }

  document.querySelectorAll(".copy-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      copyText(btn.getAttribute("data-copy") || "", btn);
    });
  });

  applyTheme(root.getAttribute("data-theme") || "light");
})();
</script>
</body>
</html>
"""
)


def _filter_buttons() -> str:
    counts = {"all": len(MODELS)}
    for _, _, category, *_ in MODELS:
        counts[category] = counts.get(category, 0) + 1
    buttons = []
    for key, label in CATEGORIES:
        pressed = "true" if key == "all" else "false"
        buttons.append(
            f'<button type="button" class="pill" data-filter="{key}" aria-pressed="{pressed}">'
            f'{escape(label)}<span class="count">{counts.get(key, 0)}</span></button>'
        )
    return "\n      ".join(buttons)


def build(out_dir: Path) -> None:
    """Write index.html and, for every model, its .svg, -dark.svg, .png, .pdf, and .tex files."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sections = []
    for name, title, category, constructor, size, written, note in MODELS:
        model = constructor()
        figure = draw(model, size)  # exactly the call the page shows
        dark_figure = draw(model, size, theme="dark")
        for suffix in ("svg", "png", "pdf", "tex"):
            figure.save(out_dir / f"{name}.{suffix}")
        dark_figure.save(out_dir / f"{name}-dark.svg")

        snippet = f"draw({written}, {size})"
        category_label = _CATEGORY_LABEL[category]
        size_label = "×".join(map(str, size))
        search = f"{name} {title} {category} {category_label} {note} {snippet}".lower()
        sections.append(
            _SECTION.substitute(
                name=name,
                title=escape(title),
                category=category,
                category_label=escape(category_label),
                size_label=size_label,
                note=escape(note),
                snippet=escape(snippet),
                snippet_attr=escape(snippet, quote=True),
                search=escape(search, quote=True),
            )
        )
    page = _PAGE.substitute(filters=_filter_buttons(), sections="".join(sections))
    (out_dir / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    default = Path(__file__).resolve().parent / "figures"
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else default)
