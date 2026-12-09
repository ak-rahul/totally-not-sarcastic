# 🛠️ Development

[← back to README](../README.md) · [Usage](usage.md) · [Training](training.md)

## Setup and checks

```bash
uv sync --all-extras
uv run pytest                                   # tests on a tiny model
uv run ruff check . && uv run ruff format --check .
sarcasm train smoke                             # whole pipeline, ~1 min on CPU
```

## 🚢 Deploy

Needs a Hugging Face token with write access (`HF_TOKEN`, a Kaggle/Colab secret, or `hf auth login`).

```bash
sarcasm hub card      # model card + labels on the live model, no retraining
sarcasm hub deploy    # replace the Space with this dashboard
```

Both take `--dry-run`.

## Project layout

```
totally-not-sarcastic/
├── app.py                    Hugging Face Space entry point
├── configs/                  training configs (YAML)
├── deploy/space_README.md    Space card, copied on deploy
├── docs/                     usage, training, development
├── scripts/                  kaggle.sh (one cell) · colab.ipynb (resumable, free T4)
├── src/sarcasm/
│   ├── text.py               cleaning + the one input encoder used everywhere
│   ├── config.py             TrainConfig / DataConfig
│   ├── data.py               loaders, dedup, balance, stratified splits
│   ├── train.py              fine-tuning with transformers.Trainer
│   ├── evaluate.py           metrics, temperature scaling, threshold, calibration
│   ├── inference.py          SarcasmDetector
│   ├── model_card.py         Hub model card
│   ├── hub.py                push model, refresh card, deploy Space
│   ├── cli.py                the sarcasm command
│   └── app/                  Gradio dashboard
├── tests/
└── .github/workflows/        CI
```

See [CHANGELOG.md](../CHANGELOG.md) for what changed from the notebook version.
