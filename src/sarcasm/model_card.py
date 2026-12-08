"""Render the Hugging Face model card (README.md) from training metadata."""

from __future__ import annotations

from typing import Any

import yaml

from sarcasm.text import ALWAYS_PAIR

DATASET_IDS = {
    "reddit": "danofer/sarcasm (Kaggle, Reddit SARC)",
    "tweet_eval": "cardiffnlp/tweet_eval (irony)",
    "headlines": "raquiba/Sarcasm_News_Headline",
    "figlang2020": "tasksource/figlang2020-sarcasm (FigLang 2020 shared task, Reddit + Twitter)",
    "isarcasm": "viethq1906/isarcasm_2022_taskA_En (iSarcasmEval 2022)",
    "epic": "CreativeLang/EPIC_Irony (majority vote)",
}


def _pct(x: Any) -> str:
    return f"{x * 100:.2f}%" if isinstance(x, (int, float)) else "—"


def render(meta: dict[str, Any], repo_id: str) -> str:
    test = meta.get("test") or {}
    overall = test.get("overall") or {
        k: meta.get(k) for k in ("accuracy", "f1", "precision", "recall")
    }
    sources = sorted(set((meta.get("data") or {}).get("train", {})) - {"all"}) or [
        "reddit",
        "tweet_eval",
        "headlines",
    ]
    eval_split = "held-out test split" if test else "validation split"

    front = {
        "license": "mit",
        "language": ["en"],
        "library_name": "transformers",
        "pipeline_tag": "text-classification",
        "base_model": meta.get("model_name", "roberta-base"),
        "tags": ["sarcasm-detection", "irony-detection", "text-classification"],
        "model-index": [
            {
                "name": repo_id.split("/")[-1],
                "results": [
                    {
                        "task": {"type": "text-classification", "name": "Sarcasm detection"},
                        "dataset": {
                            "type": "custom",
                            "name": f"sarcasm mix: {', '.join(sources)} ({eval_split})",
                        },
                        "metrics": [
                            {"type": k, "value": overall[k]}
                            for k in ("accuracy", "f1", "precision", "recall")
                            if isinstance(overall.get(k), (int, float))
                        ],
                    }
                ],
            }
        ],
    }

    rows = "\n".join(
        f"| {name} | {_pct(overall.get(key))} |"
        for name, key in [
            ("Accuracy", "accuracy"),
            ("F1", "f1"),
            ("Precision", "precision"),
            ("Recall", "recall"),
            ("ROC-AUC", "roc_auc"),
        ]
        if overall.get(key) is not None
    )

    per_source = test.get("per_source") or {}
    per_source_md = ""
    if per_source:
        per_source_md = (
            "\n### Per source (test)\n\n| Source | n | Accuracy | F1 |\n|---|---|---|---|\n"
            + "\n".join(
                f"| {s} | {m['n']:,} | {_pct(m['accuracy'])} | {_pct(m['f1'])} |"
                for s, m in per_source.items()
            )
            + "\n"
        )

    calib = ""
    if "temperature" in meta:
        cal = (test.get("calibration") or {}).get("calibrated", {})
        calib = (
            f"\nProbabilities are calibrated with temperature scaling (T = {meta['temperature']}, "
            f"fit on validation; test ECE = {cal.get('ece', '—')}). The decision threshold "
            f"tuned on validation for F1 is **{meta.get('threshold', 0.5)}**. "
            "`SarcasmDetector` applies both; a raw `pipeline` does not.\n"
        )

    if meta.get("input_format", ALWAYS_PAIR) == ALWAYS_PAIR:
        no_ctx = 'classifier({"text": "", "text_pair": "I love waiting 3 hours at the DMV."})'
        fmt_note = (
            "This version was trained with every input as a (context, message) pair; "
            "when there is no context, pass an empty `text`."
        )
    else:
        no_ctx = 'classifier("I love waiting 3 hours at the DMV.")'
        fmt_note = "Pass a plain string when there is no context, a pair when there is."

    sources_md = "\n".join(f"- {DATASET_IDS.get(s, s)}" for s in sorted(sources))
    if test:
        prep_md = (
            "Rows are cleaned (URLs and markdown stripped), de-duplicated (conflicting\n"
            "duplicate labels dropped) and class-balanced, then split stratified by source\n"
            "and label into train / validation / test. Reported numbers are on test, which\n"
            "was not used for checkpoint selection, calibration or threshold tuning."
        )
    else:
        prep_md = (
            "Rows are cleaned and class-balanced, then split 90/10 into train / validation.\n"
            "The validation split was also used to select the checkpoint, so the numbers\n"
            "above are somewhat optimistic. Retraining with the current pipeline reports\n"
            "on a separate held-out test split."
        )

    body = f"""
# {repo_id.split("/")[-1]}

Context-aware sarcasm and irony detection. Given an optional previous message
(**context**) and a **message**, predicts whether the message is sarcastic.

Source code, training pipeline and dashboard:
[github.com/ak-rahul/totally-not-sarcastic](https://github.com/ak-rahul/totally-not-sarcastic).

## Results ({eval_split})

| Metric | Score |
|---|---|
{rows}
{per_source_md}{calib}
## Usage

```python
from transformers import pipeline

classifier = pipeline("text-classification", model="{repo_id}")

# No context
{no_ctx}

# With context
classifier({{"text": "How was the flight?", "text_pair": "Oh wonderful, only delayed by four hours."}})
```

{fmt_note}

Calibrated probabilities, thresholding, batching and LIME explanations:

```python
from sarcasm import SarcasmDetector  # uv add git+https://github.com/ak-rahul/totally-not-sarcastic

det = SarcasmDetector.from_pretrained("{repo_id}")
det.predict("Oh wonderful, only delayed by four hours.", context="How was the flight?")
```

## Training data

{sources_md}

{prep_md}

## Training

- Base model: `{meta.get("model_name", "roberta-base")}`, max length {meta.get("max_len", 128)}
- Epochs {meta.get("epochs", "—")}, learning rate {meta.get("lr", "—")}, batch {meta.get("batch", "—")}, label smoothing {meta.get("label_smooth", "—")}
- Best checkpoint selected by validation F1, early stopping

## Limitations

- Sarcasm depends on tone, shared knowledge and speaker; text alone is often ambiguous.
- Training data is English Reddit, Twitter and news headlines; other domains and languages will be worse.
- Reddit labels come from self-annotation (`/s`), which is noisy.
- Do not use for moderation or decisions about individuals without human review.
"""
    return "---\n" + yaml.safe_dump(front, sort_keys=False, allow_unicode=True) + "---\n" + body
