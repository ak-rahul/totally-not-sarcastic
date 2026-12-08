---
title: Totally Not Sarcastic
emoji: 😏
colorFrom: indigo
colorTo: yellow
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
models:
  - AK-Rahul/sarcasm-roberta
short_description: Oh sure, like AI can't detect sarcasm. Context-aware.
---

# 😏 totally-not-sarcastic

Context-aware sarcasm detection: give it a message and, optionally, the message
it replies to.

- **predict**: probability dial, intensity band, LIME word attribution, adjustable threshold
- **thread**: score a whole conversation turn by turn
- **batch**: paste lines or upload a CSV, download scored results
- **model**: held-out test metrics, per-source scores, calibration
- **api**: `gradio_client`, library and CLI snippets

Model: [AK-Rahul/sarcasm-roberta](https://huggingface.co/AK-Rahul/sarcasm-roberta) ·
Code: [github.com/ak-rahul/totally-not-sarcastic](https://github.com/ak-rahul/totally-not-sarcastic)

Space variables: `SARCASM_MODEL` (model repo), `SARCASM_QUANTIZE=1` (int8, faster on CPU),
`SARCASM_LIME_SAMPLES` (default 300), `SARCASM_MAX_BATCH` (default 500).

This file is generated from `deploy/space_README.md` in the GitHub repo; edit it there.
