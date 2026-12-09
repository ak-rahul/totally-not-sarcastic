# 🧪 Training

[← back to README](../README.md) · [Usage](usage.md) · [Development](development.md)

## On Kaggle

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
| Another config | `… \| bash -s -- deberta-v3-base` |
| No push | `… \| PUSH=0 bash` |

Results land in `/kaggle/working/totally-not-sarcastic/outputs/<name>/`: the model, `training_meta.json` (metrics, per-source results, calibration, config), a model card and the data splits.

## On Colab (free T4)

**Runtime → T4 GPU**, then one cell (`NAME` is the run's folder on Drive):

```python
from google.colab import drive; drive.mount("/content/drive")
CONFIG, SETS, NAME = "roberta-large", "", "roberta-large"
!curl -LsSf https://astral.sh/uv/install.sh | sh
!git clone -q --depth 1 https://github.com/ak-rahul/totally-not-sarcastic /content/repo
%cd /content/repo
!~/.local/bin/uv pip install --system --no-sources -q -e ".[train]"
!sarcasm train {CONFIG} {SETS} --resume --output-dir /content/drive/MyDrive/sarcasm-runs/{NAME}
```

Same model as on Kaggle: each config sets `global_batch`, and one GPU makes it up with gradient accumulation.

Free sessions drop. Reconnect and run the cell again: `--resume` continues from the last checkpoint (one per epoch; `-s eval_steps=4000` saves more often, but picks the best checkpoint from a different set). Checkpoints hold optimizer state, so keep ~12 GB free on Drive for the large models, and empty Drive's Trash if space runs out: rotated checkpoints can land there.

| Config | Free T4 (one GPU) |
|---|:-:|
| `roberta-base` | ~30 min |
| `roberta-large` | ~1 h |
| `deberta-v3-large` | ~2–4 h fp32; `-s precision=fp16` may be faster (untested; training stops by itself if it diverges) |

Reddit SARC: put `danofer-sarcasm.zip` in the root of your Drive, or add `KAGGLE_USERNAME` and `KAGGLE_KEY` to Colab Secrets.

## Local GPU

```bash
uv pip install --system --no-sources -e ".[train]"
sarcasm train roberta-large --resume
```

`--resume` continues from `<output_dir>/checkpoints`; `-s eval_steps=4000` checkpoints more often than once per epoch.

## Data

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

## Configs

| Name | Base model | Pushes to | T4 time |
|---|---|---|:-:|
| `roberta-base` *(default)* | `roberta-base` | `AK-Rahul/sarcasm-roberta` (upgrades the live model) | ~40 min |
| `deberta-v3-base` | `microsoft/deberta-v3-base` | `AK-Rahul/sarcasm-deberta` | ~60–75 min |
| `roberta-large` | `roberta-large` | `AK-Rahul/sarcasm-roberta-large` | ~2 h (T4 ×2) |
| `deberta-v3-large` | `microsoft/deberta-v3-large` | `AK-Rahul/sarcasm-deberta-large` | ~3–4 h (T4 ×2) |
| `smoke` | tiny random model | | ~1 min, CPU |

Override from the command line: `--epochs`, `--model-name`, `--output-dir`, `--hub-repo`, `--max-rows`, or any key with `-s key=value` (e.g. `-s lr=2e-5`). Pick datasets with `data.sources`; repeat small ones in training with `data.upsample`, e.g. `-s 'data.upsample={isarcasm: 3, epic: 3}'`.
