<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=26&duration=3200&pause=900&color=F97316&center=true&vCenter=true&width=640&lines=Oh+great%2C+another+sarcasm+detector.;Wow.+Truly+groundbreaking.;Context-aware.+Calibrated.+Unimpressed." alt="Oh great, another sarcasm detector." />

# 😏 totally-not-sarcastic

**A transformer that reads between the lines.**

[![Model](https://img.shields.io/badge/🤗_model-sarcasm--roberta-FFD21E?style=for-the-badge)](https://huggingface.co/AK-Rahul/sarcasm-roberta)
[![Space](https://img.shields.io/badge/🤗_space-try_it_live-3B82F6?style=for-the-badge)](https://huggingface.co/spaces/AK-Rahul/totally-not-sarcastic)
[![CI](https://img.shields.io/github/actions/workflow/status/ak-rahul/totally-not-sarcastic/ci.yml?style=for-the-badge&label=CI&logo=githubactions&logoColor=white)](https://github.com/ak-rahul/totally-not-sarcastic/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-22C55E?style=for-the-badge)](LICENSE.md)

</div>

<br>

> 💬 **them:** How was the flight?<br>
> 🗨️ **you:** Oh wonderful, only delayed by four hours.
>
> 🔥 **92% sarcastic** · *Scorching*

> 💬 **them:** How was the flight?<br>
> 🗨️ **you:** Smooth, landed early. Crew was lovely.
>
> ✅ **4% sarcastic** · *Clearly Sincere*

Give it a message and, if you have it, the message it replies to. It tells you how much it means the opposite: calibrated, explained word by word, trained on six sarcasm datasets from Reddit, Twitter and the news.

```text
  ✅ ───── 🙂 ───── 😐 ───── 🤔 ───── 😬 ───── 🔥
sincere   22%     42%     58%     78%     92%   scorching
```

## ⚡ Three lines

```bash
git clone https://github.com/ak-rahul/totally-not-sarcastic && cd totally-not-sarcastic
uv sync --all-extras
uv run sarcasm p "I absolutely love Mondays."   # or open the dashboard: uv run sarcasm ui
```

```python
from sarcasm import SarcasmDetector

det = SarcasmDetector.from_pretrained("AK-Rahul/sarcasm-roberta")
det.predict("Oh wonderful, only delayed by four hours.", context="How was the flight?")
```

## 🧭 Go deeper

<table>
<tr>
<td width="33%" valign="top">

### [🐍 Use](docs/usage.md)
CLI, Python library, dashboard tabs, calling the Space, the six sarcasm bands.

</td>
<td width="33%" valign="top">

### [🧪 Train](docs/training.md)
One cell on Kaggle or Colab (resumes after a dropped session); datasets, configs, overrides.

</td>
<td width="33%" valign="top">

### [🛠️ Build](docs/development.md)
Tests, deploying the model card and Space, project layout.

</td>
</tr>
</table>

## 📈 Live model

| Accuracy | F1 | Precision | Recall |
|:-:|:-:|:-:|:-:|
| **80.6%** | **80.4%** | **81.1%** | **79.7%** |

<sub>`roberta-base` v1, measured on the validation split that also picked its checkpoint, so a little optimistic. Newer models report a separate held-out test split per source; see the model card.</sub>

## ⚠️ Fine print

Sarcasm lives in tone, shared history and who is talking; text alone is often ambiguous. Trained on English Reddit, Twitter and headlines, so other domains and languages do worse. Not for moderation or decisions about people without a human in the loop.

<div align="center">
<br>

<sub>Datasets: <a href="https://www.kaggle.com/datasets/danofer/sarcasm">SARC</a> · <a href="https://huggingface.co/datasets/cardiffnlp/tweet_eval">TweetEval</a> · <a href="https://huggingface.co/datasets/raquiba/Sarcasm_News_Headline">Headlines</a> · <a href="https://huggingface.co/datasets/tasksource/figlang2020-sarcasm">FigLang 2020</a> · <a href="https://huggingface.co/datasets/viethq1906/isarcasm_2022_taskA_En">iSarcasmEval</a> · <a href="https://huggingface.co/datasets/CreativeLang/EPIC_Irony">EPIC</a> &nbsp;·&nbsp; Models: <a href="https://huggingface.co/roberta-base">RoBERTa</a> · <a href="https://huggingface.co/microsoft/deberta-v3-base">DeBERTa-v3</a></sub>

**MIT** · [changelog](CHANGELOG.md)

<sub>Built with absolutely no sarcasm whatsoever. 🙃</sub>

</div>
