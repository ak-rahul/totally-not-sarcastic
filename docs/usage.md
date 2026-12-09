# 🐍 Using the model

[← back to README](../README.md) · [Training](training.md) · [Development](development.md)

## CLI

| Command | Does |
|---|---|
| `sarcasm p "text" -c "context"` | Score one message. `--explain` (`--lime`) adds word weights, `--json` prints JSON |
| `sarcasm thread chat.txt` | Score a conversation, one turn per line (`-` reads stdin) |
| `sarcasm batch in.csv out.csv` | Score a CSV (`text` + optional `context` column) |
| `sarcasm eval labelled.csv` | Metrics on `response, context, label[, source]`; `--full` adds calibration |
| `sarcasm ui` | Run the dashboard (`--share` for a public link) |
| `sarcasm train [config]` | Train; see [training](training.md) |
| `sarcasm hub card` · `sarcasm hub deploy` | Refresh the model card · deploy the Space; see [development](development.md#-deploy) |

Long names (`predict`, `serve`, `evaluate`, `refresh-card`, `deploy-space`) still work. Model commands take `--model` (default `$SARCASM_MODEL`, else `AK-Rahul/sarcasm-roberta`) and `--quantize` for int8 CPU inference.

## Library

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

### Plain `transformers`

```python
from transformers import pipeline

clf = pipeline("text-classification", model="AK-Rahul/sarcasm-roberta")
clf({"text": "How was the flight?", "text_pair": "Oh wonderful, only delayed by four hours."})
clf({"text": "", "text_pair": "I love Mondays."})  # v1: no context = empty first segment
```

Models trained with the current pipeline take a plain string when there is no context. Each model card shows the right call.

### Call the Space from Python

```python
from gradio_client import Client

client = Client("AK-Rahul/totally-not-sarcastic")
client.predict(
    "Oh wonderful, only delayed by four hours.", "How was the flight?", api_name="/score"
)
client.predict(["My laptop died.", "Wow, perfect timing."], api_name="/score_thread")
```

## Dashboard

| Tab | |
|---|---|
| 🎯 **predict** | Probability dial, intensity band, threshold slider, word attribution (occlusion or LIME), session history with CSV export |
| 💬 **thread** | Paste a conversation; each turn is scored as a reply to the previous one, with a timeline chart |
| 📦 **batch** | Paste lines or upload a CSV, download the scored CSV |
| 🔬 **model** | Test metrics, per-source scores, confusion matrix, reliability diagram, training config |
| 🔌 **api** | `gradio_client`, library, CLI and `transformers` snippets |

Space variables: `SARCASM_MODEL`, `SARCASM_QUANTIZE`, `SARCASM_LIME_SAMPLES` (200), `SARCASM_MAX_BATCH` (500).

## The sarcasm scale

| | Band | P(sarcastic) |
|:-:|---|:-:|
| 🔥 | **Scorching** | ≥ 92% |
| 😬 | **High Sarcasm** | 78–92% |
| 🤔 | **Moderate** | 58–78% |
| 😐 | **Borderline** | 42–58% |
| 🙂 | **Probably Sincere** | 22–42% |
| ✅ | **Clearly Sincere** | < 22% |
