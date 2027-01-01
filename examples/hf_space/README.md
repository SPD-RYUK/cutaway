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
Model Zoo tab, customize theme/labels/background, hover blocks for tooltips, and download `.svg`,
`.png`, `.pdf`, or `.tex` (standalone or `\input` snippet).

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

By default, the **Custom `nn.Module`** tab is disabled so public deployments never execute
untrusted Python. To enable it in a trusted, isolated environment:

```bash
CUTAWAY_ALLOW_CUSTOM_CODE=1 python app.py
```

## Deploy to Hugging Face Spaces

1. Create a new Gradio Space (CPU basic is enough; no GPU required).
2. Upload `app.py`, `requirements.txt`, and this `README.md` from `examples/hf_space/`.
3. Leave `CUTAWAY_ALLOW_CUSTOM_CODE` unset on public Spaces.
