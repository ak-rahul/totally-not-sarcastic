# 😏 totally-not-sarcastic

> Context-aware sarcasm and irony detection with transformers.
> Give it a message and, optionally, the message it replies to.

[![Model](https://img.shields.io/badge/🤗%20Model-AK--Rahul%2Fsarcasm--roberta-yellow)](https://huggingface.co/AK-Rahul/sarcasm-roberta)
[![Space](https://img.shields.io/badge/🤗%20Space-totally--not--sarcastic-blue)](https://huggingface.co/spaces/AK-Rahul/totally-not-sarcastic)
[![CI](https://github.com/ak-rahul/totally-not-sarcastic/actions/workflows/ci.yml/badge.svg)](https://github.com/ak-rahul/totally-not-sarcastic/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE.md)

This repo has three parts:

- a **training pipeline** that fine-tunes a transformer on six public sarcasm/irony datasets, calibrates it and pushes it to the Hugging Face Hub;
- a **Python library and CLI** (`SarcasmDetector`, `sarcasm …`) for scoring single messages, conversations and CSV files;
- a **Gradio dashboard**, deployed as the Hugging Face Space above.

Everything is managed with [uv](https://docs.astral.sh/uv/).

---

## Performance

Current deployed model (`roberta-base`, v1):

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 80.57% |
| F1        | 80.39% |
| Precision | 81.14% |
| Recall    | 79.66% |

These v1 numbers are on the validation split that was also used to pick the
checkpoint, so they are somewhat optimistic. Models trained with the current
pipeline report on a separate held-out **test** split, per source, with
calibration error; the dashboard's **model** tab and the model card show them.

---

## Quick start

```bash
git clone https://github.com/ak-rahul/totally-not-sarcastic
cd totally-not-sarcastic
uv sync --all-extras          # creates .venv from uv.lock

uv run sarcasm predict "Oh wonderful, only delayed by four hours." -c "How was the flight?"
uv run sarcasm serve           # dashboard on http://127.0.0.1:7860
```

### Library

```bash
uv add git+https://github.com/ak-rahul/totally-not-sarcastic
```

```python
from sarcasm import SarcasmDetector

det = SarcasmDetector.from_pretrained("AK-Rahul/sarcasm-roberta")

pred = det.predict("Oh wonderful, only delayed by four hours.", context="How was the flight?")
pred.p_sarcastic, pred.label, pred.band.label  # 0.92, 'sarcastic', '🔥 Scorching'

det.predict_batch(["Love this.", "Thanks, that helped."])
det.predict_thread(["My laptop died.", "Wow, perfect timing.", "Recovered it from the cloud."])
det.explain("I absolutely love Mondays.")  # fast word attribution (occlusion)
det.explain("I absolutely love Mondays.", method="lime")  # LIME
```

`SarcasmDetector` reads `training_meta.json` from the model repo and applies the
model's input format, temperature (calibrated probabilities) and decision
threshold. Set `SARCASM_QUANTIZE=1` (or `quantize=True`) for int8 CPU inference:
about 2.5× faster, about 0.6 points less accurate on the v1 model.

### CLI

```bash
uv run sarcasm predict "I absolutely love Mondays." --explain [--lime] [--json]
uv run sarcasm thread conversation.txt              # one turn per line, or - for stdin
uv run sarcasm batch comments.csv scored.csv --text-col text --context-col context
uv run sarcasm evaluate labelled.csv --full         # columns: response, context, label[, source]
uv run sarcasm serve [--model path-or-repo] [--share]
uv run sarcasm train --config configs/roberta-base.yaml [--push]
uv run sarcasm hub refresh-card | deploy-space | push   # see "Deploying"
```

Every model-loading command takes `--model` (default `$SARCASM_MODEL`, else `AK-Rahul/sarcasm-roberta`).

### Plain `transformers`

```python
from transformers import pipeline

clf = pipeline("text-classification", model="AK-Rahul/sarcasm-roberta")
clf({"text": "How was the flight?", "text_pair": "Oh wonderful, only delayed by four hours."})
clf({"text": "", "text_pair": "I love Mondays."})  # v1: no context = empty first segment
```

Models trained with the current pipeline take a plain string when there is no
context. The model card for each version shows the right call.

---

## Dashboard

| Tab | What it does |
|---|---|
| **predict** | Probability dial, intensity band, threshold slider, word attribution (fast occlusion or LIME), per-session history with CSV export |
| **thread** | Paste a conversation; each turn is scored as a reply to the previous one, with a timeline chart |
| **batch** | Paste lines or upload a CSV (`text` + optional `context` column), download the scored CSV |
| **model** | Test metrics, per-source scores, confusion matrix, reliability diagram, training config — all read from the model's metadata |
| **api** | `gradio_client`, library, CLI and `transformers` snippets |

Programmatic access to the Space:

```python
from gradio_client import Client

client = Client("AK-Rahul/totally-not-sarcastic")
client.predict(
    "Oh wonderful, only delayed by four hours.", "How was the flight?", api_name="/score"
)
client.predict(["My laptop died.", "Wow, perfect timing."], api_name="/score_thread")
```

Space settings (environment variables): `SARCASM_MODEL`, `SARCASM_QUANTIZE`,
`SARCASM_LIME_SAMPLES` (default 200), `SARCASM_MAX_BATCH` (default 500).

---

## Training

### Data

| Source | Key | Context | Notes |
|---|---|---|---|
| Reddit SARC ([danofer/sarcasm](https://www.kaggle.com/datasets/danofer/sarcasm)) | `reddit` | ✅ parent comment | random 90k of ~1M; self-labelled with `/s` |
| [TweetEval irony](https://huggingface.co/datasets/cardiffnlp/tweet_eval) | `tweet_eval` | — | train + validation only; official test kept out |
| [News headlines](https://huggingface.co/datasets/raquiba/Sarcasm_News_Headline) | `headlines` | — | The Onion vs HuffPost |
| [FigLang 2020 shared task](https://huggingface.co/datasets/tasksource/figlang2020-sarcasm) | `figlang2020` | ✅ thread | Reddit + Twitter; last turn used as context |
| [iSarcasmEval 2022](https://huggingface.co/datasets/viethq1906/isarcasm_2022_taskA_En) | `isarcasm` | — | sarcasm labelled by the authors themselves |
| [EPIC irony](https://huggingface.co/datasets/CreativeLang/EPIC_Irony) | `epic` | ✅ parent post | ~5 annotators each; majority vote, ties dropped |

The pipeline cleans text, removes duplicates (and duplicates with conflicting
labels), balances classes and splits train / validation / test stratified by
source and label. Validation picks the checkpoint (best F1), fits the
temperature and tunes the decision threshold; test is used once, for the
reported numbers.

Reddit SARC is not on the Hub: put `danofer-sarcasm.zip` or
`train-balanced-sarcasm.csv` in `data/raw/` (or the root of your Google Drive on
Colab), or configure Kaggle credentials and it is fetched with `kagglehub`.
Choose sources with `data.sources` in the config.

### Configs

| Config | Base model | Pushes to | T4 time |
|---|---|---|---|
| `configs/roberta-base.yaml` (default) | `roberta-base` | `AK-Rahul/sarcasm-roberta` (upgrades the deployed model) | ~40 min |
| `configs/deberta-v3-base.yaml` | `microsoft/deberta-v3-base` | `AK-Rahul/sarcasm-deberta` | ~60–75 min (fp32) |
| `configs/smoke.yaml` | tiny random model | — | ~1 min on CPU |

Override any key from the command line: `--epochs`, `--model-name`,
`--output-dir`, `--hub-repo`, `--max-rows`.

### Google Colab (T4)

Runtime → Change runtime type → T4 GPU. Add `HF_TOKEN` (write access) to Colab
Secrets. Then:

```bash
!curl -LsSf https://astral.sh/uv/install.sh | sh
!git clone https://github.com/ak-rahul/totally-not-sarcastic
%cd totally-not-sarcastic
# --no-sources keeps Colab's CUDA build of torch
!~/.local/bin/uv pip install --system --no-sources -e ".[train]"
!sarcasm train --config configs/roberta-base.yaml --push
```

Outputs land in `outputs/<name>/`: the model, `training_meta.json` (metrics,
per-source results, calibration, config) and a generated model card
(`README.md`). The data splits are saved under `outputs/<name>/data/` for
re-evaluation with `sarcasm evaluate`.

---

## Deploying

Both commands need a Hugging Face token with write access (`HF_TOKEN`, Colab
secret or `hf auth login`).

```bash
# Upgrade the deployed model repo in place without retraining: add a model card,
# human-readable labels and the input-format field the dashboard reads.
uv run sarcasm hub refresh-card [--dry-run]

# Replace the Space with this dashboard. requirements.txt is exported from uv.lock.
uv run sarcasm hub deploy-space [--dry-run]
```

The **Deploy Space** GitHub workflow runs the tests and both commands on demand
(Actions → Deploy Space → Run workflow; needs an `HF_TOKEN` repository secret).

---

## Development

```bash
uv sync --all-extras
uv run pytest            # unit + integration tests on a tiny model
uv run ruff check . && uv run ruff format --check .
uv run sarcasm train --config configs/smoke.yaml   # full pipeline in ~1 min on CPU
```

```
totally-not-sarcastic/
├── app.py                    # Hugging Face Space entry point
├── configs/                  # training configs (YAML)
├── deploy/space_README.md    # Space card, copied on deploy
├── src/sarcasm/
│   ├── text.py               # cleaning + the single input encoder used everywhere
│   ├── config.py             # TrainConfig / DataConfig
│   ├── data.py               # dataset loaders, dedup, balance, stratified splits
│   ├── train.py              # fine-tuning with transformers.Trainer
│   ├── evaluate.py           # metrics, temperature scaling, threshold, calibration
│   ├── inference.py          # SarcasmDetector
│   ├── model_card.py         # Hub model card
│   ├── hub.py                # push model, refresh card, deploy Space
│   ├── cli.py                # `sarcasm` command
│   └── app/                  # Gradio dashboard (ui, components, charts, theme.css)
├── tests/
└── .github/workflows/        # CI, Space deployment
```

See [CHANGELOG.md](CHANGELOG.md) for what changed from the notebook version.

---

## Limitations

Sarcasm depends on tone, shared knowledge and who is speaking; text alone is
often ambiguous. Training data is English Reddit, Twitter and news headlines,
so other domains and languages do worse. Do not use it for moderation or
decisions about people without human review.

## License

MIT, see [LICENSE.md](LICENSE.md).

## Credits

Datasets: [Reddit SARC](https://www.kaggle.com/datasets/danofer/sarcasm) (Khodak et al.),
[TweetEval](https://huggingface.co/datasets/cardiffnlp/tweet_eval),
[News Headlines](https://huggingface.co/datasets/raquiba/Sarcasm_News_Headline) (Misra),
[FigLang 2020](https://huggingface.co/datasets/tasksource/figlang2020-sarcasm) (Ghosh et al.),
[iSarcasmEval](https://huggingface.co/datasets/viethq1906/isarcasm_2022_taskA_En) (Abu Farha et al.),
[EPIC](https://huggingface.co/datasets/CreativeLang/EPIC_Irony) (Frenda et al.).
Models: [RoBERTa](https://huggingface.co/roberta-base), [DeBERTa-v3](https://huggingface.co/microsoft/deberta-v3-base).
