<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=26&duration=3200&pause=900&color=F97316&center=true&vCenter=true&width=640&lines=Oh+great%2C+another+sarcasm+detector.;Wow.+Truly+groundbreaking.;Context-aware.+Calibrated.+Unimpressed." alt="Oh great, another sarcasm detector." />

# 😏 totally-not-sarcastic

**A transformer that reads between the lines.**<br>
Give it a message and, optionally, the message it replies to. It tells you how much it means the opposite.

[![Model](https://img.shields.io/badge/🤗_model-sarcasm--roberta-FFD21E?style=for-the-badge)](https://huggingface.co/AK-Rahul/sarcasm-roberta)
[![Space](https://img.shields.io/badge/🤗_space-try_it_live-3B82F6?style=for-the-badge)](https://huggingface.co/spaces/AK-Rahul/totally-not-sarcastic)
[![CI](https://img.shields.io/github/actions/workflow/status/ak-rahul/totally-not-sarcastic/ci.yml?style=for-the-badge&label=CI&logo=githubactions&logoColor=white)](https://github.com/ak-rahul/totally-not-sarcastic/actions/workflows/ci.yml)
[![uv](https://img.shields.io/badge/uv-managed-DE5FE9?style=for-the-badge&logo=uv&logoColor=white)](https://docs.astral.sh/uv/)
[![License](https://img.shields.io/badge/license-MIT-22C55E?style=for-the-badge)](LICENSE.md)

[**Try it**](https://huggingface.co/spaces/AK-Rahul/totally-not-sarcastic) ·
[Quick start](#-quick-start) ·
[CLI](#-cli) ·
[Train on Kaggle](#-train-on-kaggle) ·
[Deploy](#-deploy)

</div>

```console
$ sarcasm p "Oh wonderful, only delayed by four hours." -c "How was the flight?"
🔥 Scorching  P(sarcastic)=92.0%  -> sarcastic
```

<br>

## ✨ What's inside

<table>
<tr>
<td width="33%" valign="top">

### 🧪 Train
Fine-tune RoBERTa or DeBERTa on **six** public sarcasm and irony datasets, calibrate the probabilities and push to the Hub. One cell on Kaggle.

</td>
<td width="33%" valign="top">

### 🐍 Use
`SarcasmDetector` and the `sarcasm` command score single messages, whole conversations and CSV files, with word-level explanations.

</td>
<td width="33%" valign="top">

### 📊 Explore
A Gradio dashboard with a probability dial, thread timeline, batch scoring and model diagnostics, live on Hugging Face Spaces.

</td>
</tr>
</table>

## 🌡️ The sarcasm scale

Every prediction lands in one of six bands:

| | Band | P(sarcastic) |
|:-:|---|:-:|
| 🔥 | **Scorching** | ≥ 92% |
| 😬 | **High Sarcasm** | 78–92% |
| 🤔 | **Moderate** | 58–78% |
| 😐 | **Borderline** | 42–58% |
| 🙂 | **Probably Sincere** | 22–42% |
| ✅ | **Clearly Sincere** | < 22% |

## 📈 Performance

Deployed model: `roberta-base`, v1.

| Accuracy | F1 | Precision | Recall |
|:-:|:-:|:-:|:-:|
| **80.57%** | **80.39%** | **81.14%** | **79.66%** |

> [!NOTE]
> The v1 numbers come from the validation split that also picked the checkpoint, so they are somewhat optimistic. Models trained with the current pipeline report on a separate held-out **test** split, per source, with calibration error. The dashboard's **model** tab and the model card show them.

<br>

## 🚀 Quick start

```bash
git clone https://github.com/ak-rahul/totally-not-sarcastic && cd totally-not-sarcastic
uv sync --all-extras
```

> [!TIP]
> Activate the environment once (`source .venv/bin/activate`, or `.venv\Scripts\activate` on Windows) and every command below is just `sarcasm …`. Without it, put `uv run` in front.

```bash
sarcasm p "I absolutely love Mondays."      # score a message
sarcasm ui                                  # dashboard on http://127.0.0.1:7860
```

## 💻 CLI

| Command | Does |
|---|---|
| `sarcasm p "text" -c "context"` | Score one message. Add `--explain` (`--lime`) for word weights, `--json` for JSON |
| `sarcasm thread chat.txt` | Score a conversation, one turn per line (`-` reads stdin) |
| `sarcasm batch in.csv out.csv` | Score a CSV (`text` + optional `context` column) |
| `sarcasm eval labelled.csv` | Metrics on `response, context, label[, source]`; `--full` adds calibration |
| `sarcasm ui` | Run the dashboard (`--share` for a public link) |
| `sarcasm train` | Train with `configs/roberta-base.yaml`; `sarcasm train deberta-v3-base --push` for another config; `-s max_length=256` overrides any key |
| `sarcasm hub card` · `sarcasm hub deploy` | Refresh the model card · deploy the Space |

Long names (`predict`, `serve`, `evaluate`, `refresh-card`, `deploy-space`) still work. Model commands take `--model` (default `$SARCASM_MODEL`, else `AK-Rahul/sarcasm-roberta`) and `--quantize` for int8 CPU inference.

## 🐍 Library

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
det.explain("I absolutely love Mondays.")  # occlusion, fast
det.explain("I absolutely love Mondays.", method="lime")  # LIME
```

`SarcasmDetector` reads `training_meta.json` from the model repo and applies the model's input format, temperature (calibrated probabilities) and decision threshold. `SARCASM_QUANTIZE=1` (or `quantize=True`) gives int8 CPU inference: about 2.5× faster, about 0.6 points less accurate on v1.

<details>
<summary><b>Plain <code>transformers</code></b></summary>

```python
from transformers import pipeline

clf = pipeline("text-classification", model="AK-Rahul/sarcasm-roberta")
clf({"text": "How was the flight?", "text_pair": "Oh wonderful, only delayed by four hours."})
clf({"text": "", "text_pair": "I love Mondays."})  # v1: no context = empty first segment
```

Models trained with the current pipeline take a plain string when there is no context. Each model card shows the right call.

</details>

<details>
<summary><b>Call the Space from Python</b></summary>

```python
from gradio_client import Client

client = Client("AK-Rahul/totally-not-sarcastic")
client.predict(
    "Oh wonderful, only delayed by four hours.", "How was the flight?", api_name="/score"
)
client.predict(["My laptop died.", "Wow, perfect timing."], api_name="/score_thread")
```

</details>

<br>

## 📊 Dashboard

| Tab | |
|---|---|
| 🎯 **predict** | Probability dial, intensity band, threshold slider, word attribution (occlusion or LIME), session history with CSV export |
| 💬 **thread** | Paste a conversation; each turn is scored as a reply to the previous one, with a timeline chart |
| 📦 **batch** | Paste lines or upload a CSV, download the scored CSV |
| 🔬 **model** | Test metrics, per-source scores, confusion matrix, reliability diagram, training config |
| 🔌 **api** | `gradio_client`, library, CLI and `transformers` snippets |

Space variables: `SARCASM_MODEL`, `SARCASM_QUANTIZE`, `SARCASM_LIME_SAMPLES` (200), `SARCASM_MAX_BATCH` (500).

<br>

## 🧪 Train on Kaggle

1. New notebook → **Accelerator:** GPU T4 · **Internet:** on
2. **Add-ons → Secrets:** add `HF_TOKEN` (write access) and attach it
3. *(optional)* **Add Input:** dataset `danofer/sarcasm`. Without it, Reddit SARC is fetched with `kagglehub`.
4. Run one cell:

```bash
!curl -sL https://raw.githubusercontent.com/ak-rahul/totally-not-sarcastic/main/scripts/kaggle.sh | bash
```

That installs uv, clones the repo, trains `roberta-base` and pushes it to `AK-Rahul/sarcasm-roberta`.

| Variant | Cell |
|---|---|
| DeBERTa-v3 | `… \| bash -s -- deberta-v3-base` |
| No push | `… \| PUSH=0 bash` |

Results land in `/kaggle/working/totally-not-sarcastic/outputs/<name>/`: the model, `training_meta.json` (metrics, per-source results, calibration, config), a model card and the data splits.

<details>
<summary><b>Colab or a local GPU</b></summary>

```bash
uv pip install --system --no-sources -e ".[train]"   # Colab: keeps its CUDA torch
sarcasm train --push
```

On Colab, put `HF_TOKEN` in Colab Secrets and `danofer-sarcasm.zip` in the root of your Drive (or let `kagglehub` fetch it).

</details>

### 🗂️ Data

```mermaid
flowchart LR
    A[6 datasets] --> B[clean + dedupe] --> C[balance] --> D{split by source + label}
    D -->|80%| E[train]
    D -->|10%| F[validation<br/>checkpoint · temperature · threshold]
    D -->|10%| G[test<br/>reported once]
```

| Source | Key | Context | Notes |
|---|---|:-:|---|
| [Reddit SARC](https://www.kaggle.com/datasets/danofer/sarcasm) | `reddit` | ✅ parent | random 90k of ~1M; self-labelled with `/s` |
| [TweetEval irony](https://huggingface.co/datasets/cardiffnlp/tweet_eval) | `tweet_eval` | | official test kept out |
| [News headlines](https://huggingface.co/datasets/raquiba/Sarcasm_News_Headline) | `headlines` | | The Onion vs HuffPost |
| [FigLang 2020](https://huggingface.co/datasets/tasksource/figlang2020-sarcasm) | `figlang2020` | ✅ thread | Reddit + Twitter |
| [iSarcasmEval 2022](https://huggingface.co/datasets/viethq1906/isarcasm_2022_taskA_En) | `isarcasm` | | labelled by the authors themselves |
| [EPIC irony](https://huggingface.co/datasets/CreativeLang/EPIC_Irony) | `epic` | ✅ parent | ~5 annotators each, majority vote |

### ⚙️ Configs

| Name | Base model | Pushes to | T4 time |
|---|---|---|:-:|
| `roberta-base` *(default)* | `roberta-base` | `AK-Rahul/sarcasm-roberta` (upgrades the live model) | ~40 min |
| `deberta-v3-base` | `microsoft/deberta-v3-base` | `AK-Rahul/sarcasm-deberta` | ~60–75 min |
| `roberta-large` | `roberta-large` | `AK-Rahul/sarcasm-roberta-large` | ~2 h (T4 ×2) |
| `deberta-v3-large` | `microsoft/deberta-v3-large` | `AK-Rahul/sarcasm-deberta-large` | ~3–4 h (T4 ×2) |
| `smoke` | tiny random model | | ~1 min, CPU |

Override from the command line: `--epochs`, `--model-name`, `--output-dir`, `--hub-repo`, `--max-rows`, or any key with `-s key=value` (e.g. `-s lr=2e-5`). Pick datasets with `data.sources`; repeat small ones in training with `data.upsample`, e.g. `-s 'data.upsample={isarcasm: 3, epic: 3}'`.

<br>

## 🚢 Deploy

Needs a Hugging Face token with write access (`HF_TOKEN`, a Kaggle/Colab secret, or `hf auth login`).

```bash
sarcasm hub card      # model card + labels on the live model, no retraining
sarcasm hub deploy    # replace the Space with this dashboard
```

Both take `--dry-run`.

## 🛠️ Development

```bash
uv sync --all-extras
uv run pytest                                   # tests on a tiny model
uv run ruff check . && uv run ruff format --check .
sarcasm train smoke                             # whole pipeline, ~1 min on CPU
```

<details>
<summary><b>Project layout</b></summary>

```
totally-not-sarcastic/
├── app.py                    Hugging Face Space entry point
├── configs/                  training configs (YAML)
├── deploy/space_README.md    Space card, copied on deploy
├── scripts/kaggle.sh         one-cell Kaggle training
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

</details>

See [CHANGELOG.md](CHANGELOG.md) for what changed from the notebook version.

<br>

## ⚠️ Limitations

Sarcasm depends on tone, shared knowledge and who is speaking; text alone is often ambiguous. Training data is English Reddit, Twitter and news headlines, so other domains and languages do worse. Do not use it for moderation or decisions about people without human review.

## 🙏 Credits

**Datasets:** [Reddit SARC](https://www.kaggle.com/datasets/danofer/sarcasm) (Khodak et al.) ·
[TweetEval](https://huggingface.co/datasets/cardiffnlp/tweet_eval) ·
[News Headlines](https://huggingface.co/datasets/raquiba/Sarcasm_News_Headline) (Misra) ·
[FigLang 2020](https://huggingface.co/datasets/tasksource/figlang2020-sarcasm) (Ghosh et al.) ·
[iSarcasmEval](https://huggingface.co/datasets/viethq1906/isarcasm_2022_taskA_En) (Abu Farha et al.) ·
[EPIC](https://huggingface.co/datasets/CreativeLang/EPIC_Irony) (Frenda et al.)<br>
**Models:** [RoBERTa](https://huggingface.co/roberta-base) · [DeBERTa-v3](https://huggingface.co/microsoft/deberta-v3-base)

<div align="center">
<br>

**MIT** · see [LICENSE.md](LICENSE.md)

<sub>Built with absolutely no sarcasm whatsoever. 🙃</sub>

</div>
