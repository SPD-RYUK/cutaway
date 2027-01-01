---
title: cutaway
emoji: 🧊
colorFrom: yellow
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
short_description: Draw any PyTorch CNN as a 3D diagram in one line
---

# cutaway Space

Interactive CPU demo for [cutaway](https://github.com/SPD-RYUK/cutaway). Pick a model from the
**Model Zoo** tab or compose a sequential network safely in the **Custom CNN Builder** tab,
customize theme/labels/background, hover blocks for tooltips, and download `.svg`, `.png`,
`.pdf`, or `.tex` (standalone or `\input` snippet).

For arbitrary Python `nn.Module` classes with custom control flow or skip connections, run the
`cutaway` CLI locally or open `examples/cutaway_quickstart.ipynb` in Google Colab.

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

## Deploy to Hugging Face Spaces

1. Create a new Gradio Space (CPU basic is enough; no GPU required).
2. Upload `app.py`, `requirements.txt`, and this `README.md` from `examples/hf_space/`.
