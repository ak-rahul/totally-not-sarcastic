"""Dashboard layout and event handlers."""

from __future__ import annotations

import logging
import os
import tempfile
import threading
from datetime import datetime
from typing import Any

import gradio as gr
import pandas as pd

from sarcasm.app import charts
from sarcasm.app import components as ui
from sarcasm.config import DEFAULT_MODEL_REPO
from sarcasm.inference import SarcasmDetector

log = logging.getLogger(__name__)

MAX_BATCH = int(os.environ.get("SARCASM_MAX_BATCH", "500"))
MAX_THREAD = 50
LIME_SAMPLES = int(os.environ.get("SARCASM_LIME_SAMPLES", "200"))
EXPLAIN_FAST, EXPLAIN_LIME, EXPLAIN_OFF = "fast (occlusion)", "LIME", "off"
HISTORY_COLUMNS = ["time", "context", "message", "verdict", "p_sarcastic"]

EXAMPLES = [
    ["How was the surgery?", "Oh perfect, I only lost feeling in my left hand."],
    ["Did you enjoy the concert?", "Every off-key note was a gift to my ears."],
    ["How was traffic today?", "Two hours for 10 km. Really efficient city planning."],
    ["", "I absolutely love Mondays. Best day of the week."],
    ["Are you ready for the exam?", "Never been more prepared in my entire life."],
    ["Did the presentation go well?", "Yes, the client signed immediately — it was great."],
    ["", "Scientists say sleeping more is the best productivity hack."],
    ["How was the flight?", "Oh wonderful, only delayed by four hours."],
]

THREAD_EXAMPLE = """My laptop died the night before the deadline.
Wow, perfect timing as always.
Yeah, I managed to recover most of it from the cloud though.
Great, so technology works after all.
Honestly I'm just relieved it's done."""

_detector: SarcasmDetector | None = None
_lock = threading.Lock()


def get_detector() -> SarcasmDetector:
    """Process-wide detector, loaded once from $SARCASM_MODEL (default: the Hub model)."""
    global _detector
    with _lock:
        if _detector is None:
            _detector = SarcasmDetector.from_pretrained(
                os.environ.get("SARCASM_MODEL", DEFAULT_MODEL_REPO)
            )
        return _detector


def _short(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def _write_csv(df: pd.DataFrame, stem: str) -> str:
    fd, path = tempfile.mkstemp(prefix=f"{stem}-", suffix=".csv")
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
        df.to_csv(fh, index=False)
    return path


def build_demo(detector: SarcasmDetector | None = None) -> gr.Blocks:
    det = detector or get_detector()
    meta = det.meta
    model_id = det.source or DEFAULT_MODEL_REPO
    runtime = {
        "device": det.device.type,
        "int8": bool((meta.get("runtime") or {}).get("quantized")),
        "input_format": det.input_format,
    }

    # ── handlers ────────────────────────────────────────────────────────────
    def predict(context: str, message: str, threshold: float, history: list):
        history = list(history or [])
        message, context = (message or "").strip(), (context or "").strip()
        if not message:
            return ui.notice("Enter a message to classify."), None, _history_df(history), history
        pred = det.predict(message, context, threshold=threshold)
        history.append(
            {
                "time": datetime.now().strftime("%H:%M:%S"),
                "context": context,
                "message": message,
                "verdict": "sarcastic" if pred.is_sarcastic else "not sarcastic",
                "p_sarcastic": round(pred.p_sarcastic, 4),
            }
        )
        return ui.result_card(pred), None, _history_df(history), history

    def explain(context: str, message: str, method: str):
        """Runs after predict, so the verdict shows before the slower attribution."""
        message = (message or "").strip()
        if not message or method == EXPLAIN_OFF:
            return None
        try:
            words = det.explain(
                message,
                context,
                method="lime" if method == EXPLAIN_LIME else "occlusion",
                num_samples=LIME_SAMPLES,
            )
            return charts.word_attribution(words)
        except Exception as exc:  # explanations are best-effort
            log.warning("explanation failed: %s", exc)
            return None

    def _history_df(history: list) -> pd.DataFrame:
        if not history:
            return pd.DataFrame(columns=HISTORY_COLUMNS)
        df = pd.DataFrame(history)[HISTORY_COLUMNS]
        df["context"] = df["context"].map(lambda s: _short(s, 50) or "—")
        df["message"] = df["message"].map(lambda s: _short(s, 70))
        df["p_sarcastic"] = df["p_sarcastic"].map(lambda p: f"{p:.1%}")
        return df.iloc[::-1]

    def export_history(history: list):
        if not history:
            gr.Info("Nothing to export yet.")
            return gr.update(value=None, visible=False)
        return gr.update(value=_write_csv(pd.DataFrame(history), "sarcasm-history"), visible=True)

    def clear_history():
        return [], pd.DataFrame(columns=HISTORY_COLUMNS), gr.update(value=None, visible=False)

    def thread(text: str, threshold: float):
        turns = [t.strip() for t in (text or "").splitlines() if t.strip()][:MAX_THREAD]
        if not turns:
            return pd.DataFrame(), None
        preds = det.predict_thread(turns, threshold=threshold)
        df = pd.DataFrame(
            {
                "turn": range(1, len(preds) + 1),
                "message": [p.text for p in preds],
                "replying to": [_short(p.context, 60) or "—" for p in preds],
                "p_sarcastic": [f"{p.p_sarcastic:.1%}" for p in preds],
                "intensity": [p.band.label for p in preds],
            }
        )
        return df, charts.thread_timeline(preds)

    def batch(context: str, messages: str, upload: str | None, threshold: float):
        if upload:
            src = pd.read_csv(upload)
            text_col = next(
                (c for c in src.columns if c.lower() in {"text", "message", "response", "comment"}),
                src.columns[0],
            )
            texts = src[text_col].fillna("").astype(str).tolist()
            ctx_col = next(
                (c for c in src.columns if c.lower() in {"context", "parent", "parent_comment"}),
                None,
            )
            ctxs = (
                src[ctx_col].fillna("").astype(str).tolist()
                if ctx_col
                else [context or ""] * len(texts)
            )
        else:
            texts = [m.strip() for m in (messages or "").splitlines() if m.strip()]
            ctxs = [context or ""] * len(texts)
        keep = [i for i, t in enumerate(texts) if t.strip()][:MAX_BATCH]
        if not keep:
            return (
                pd.DataFrame(),
                gr.update(value=None, visible=False),
                ui.notice("No messages found."),
            )
        texts, ctxs = [texts[i] for i in keep], [ctxs[i] for i in keep]
        preds = det.predict_batch(texts, ctxs, threshold=threshold)
        df = pd.DataFrame(
            {
                "context": ctxs,
                "message": texts,
                "verdict": ["sarcastic" if p.is_sarcastic else "not sarcastic" for p in preds],
                "p_sarcastic": [round(p.p_sarcastic, 4) for p in preds],
                "intensity": [p.band.label for p in preds],
            }
        )
        n_sarc = sum(p.is_sarcastic for p in preds)
        summary = (
            f'<div class="tns-hint">{len(preds)} messages · {n_sarc} sarcastic '
            f"({n_sarc / len(preds):.0%}) · threshold {threshold:.2f}"
            + (f" · capped at {MAX_BATCH}" if len(keep) == MAX_BATCH else "")
            + "</div>"
        )
        return df, gr.update(value=_write_csv(df, "sarcasm-batch"), visible=True), summary

    def score(text: str, context: str = "") -> dict[str, Any]:
        """Score one message. Returns label, calibrated P(sarcastic), confidence and intensity."""
        return det.predict(text, context).to_dict()

    def score_thread(turns: list[str]) -> list[dict[str, Any]]:
        """Score a conversation; each turn is read as a reply to the previous one."""
        return [p.to_dict() for p in det.predict_thread(turns[:MAX_THREAD])]

    # ── layout ──────────────────────────────────────────────────────────────
    with gr.Blocks(title="😏 totally-not-sarcastic") as demo:
        gr.HTML(ui.header(meta, model_id))
        history = gr.State([])

        with gr.Tabs():
            with gr.Tab("/ predict"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, min_width=340):
                        ctx_box = gr.Textbox(
                            label="Context (the message being replied to, optional)",
                            placeholder="e.g. How was your day?",
                            lines=2,
                            max_lines=6,
                        )
                        msg_box = gr.Textbox(
                            label="Message to classify",
                            placeholder="e.g. Just the best day of my entire life.",
                            lines=3,
                            max_lines=8,
                        )
                        with gr.Row():
                            threshold = gr.Slider(
                                0.05,
                                0.95,
                                value=det.threshold,
                                step=0.01,
                                label="Decision threshold",
                                info="calibrated default" if "threshold" in meta else "default 0.5",
                            )
                            explain_method = gr.Radio(
                                [EXPLAIN_FAST, EXPLAIN_LIME, EXPLAIN_OFF],
                                value=EXPLAIN_FAST,
                                label="Word attribution",
                                info="occlusion: one batched pass · LIME: slower, models word interactions",
                            )
                        pred_btn = gr.Button("→ Detect sarcasm", variant="primary", size="lg")
                        gr.HTML(
                            '<div class="tns-hint">💡 Context helps a lot with conversational sarcasm.</div>'
                        )
                        gr.Examples(
                            EXAMPLES,
                            inputs=[ctx_box, msg_box],
                            label="Examples",
                            examples_per_page=8,
                        )
                    with gr.Column(scale=1, min_width=340):
                        result = gr.HTML(ui.EMPTY_RESULT)
                        lime_plot = gr.Plot(show_label=False)

                with gr.Accordion("📋 History (this session only)", open=False):
                    hist_df = gr.Dataframe(
                        value=pd.DataFrame(columns=HISTORY_COLUMNS), wrap=True, interactive=False
                    )
                    with gr.Row():
                        export_btn = gr.Button("↓ Export CSV", size="sm")
                        clear_btn = gr.Button("✕ Clear", size="sm", variant="secondary")
                    export_file = gr.File(label="Download", visible=False)

                inputs = [ctx_box, msg_box, threshold, history]
                outputs = [result, lime_plot, hist_df, history]
                for trigger in (pred_btn.click, msg_box.submit):
                    trigger(predict, inputs, outputs, api_visibility="private").then(
                        explain,
                        [ctx_box, msg_box, explain_method],
                        lime_plot,
                        api_visibility="private",
                    )
                export_btn.click(export_history, history, export_file, api_visibility="private")
                clear_btn.click(
                    clear_history, None, [history, hist_df, export_file], api_visibility="private"
                )

            with gr.Tab("/ thread"):
                gr.HTML(
                    '<div class="tns-hint">Paste a conversation, one turn per line. Each turn is scored as a reply to the one before it.</div>'
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1):
                        thread_box = gr.Textbox(
                            label="Conversation", lines=10, value=THREAD_EXAMPLE
                        )
                        thread_thr = gr.Slider(
                            0.05, 0.95, value=det.threshold, step=0.01, label="Decision threshold"
                        )
                        thread_btn = gr.Button("→ Analyse thread", variant="primary")
                    with gr.Column(scale=1):
                        thread_plot = gr.Plot(show_label=False)
                thread_df = gr.Dataframe(wrap=True, interactive=False)
                thread_btn.click(
                    thread,
                    [thread_box, thread_thr],
                    [thread_df, thread_plot],
                    api_visibility="private",
                )

            with gr.Tab("/ batch"):
                gr.HTML(
                    '<div class="tns-hint">One message per line, or upload a CSV with a <code>text</code> '
                    f"column (and optional <code>context</code> column). Up to {MAX_BATCH} rows.</div>"
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=2):
                        batch_ctx = gr.Textbox(
                            label="Shared context (optional, ignored if the CSV has a context column)",
                            lines=1,
                        )
                        batch_msgs = gr.Textbox(
                            label="Messages, one per line",
                            lines=8,
                            placeholder="Oh just absolutely wonderful\nThe beach was nice, I enjoyed it\nSure, I love losing my luggage",
                        )
                    with gr.Column(scale=1):
                        batch_file = gr.File(
                            label="…or upload CSV", file_types=[".csv"], type="filepath"
                        )
                        batch_thr = gr.Slider(
                            0.05, 0.95, value=det.threshold, step=0.01, label="Decision threshold"
                        )
                        batch_btn = gr.Button("→ Classify all", variant="primary")
                batch_summary = gr.HTML()
                batch_out = gr.Dataframe(wrap=True, interactive=False)
                batch_dl = gr.File(label="Download results", visible=False)
                batch_btn.click(
                    batch,
                    [batch_ctx, batch_msgs, batch_file, batch_thr],
                    [batch_out, batch_dl, batch_summary],
                    api_visibility="private",
                )

            with gr.Tab("/ model"):
                _model_tab(meta, runtime)

            with gr.Tab("/ api"):
                gr.Markdown(_api_docs(model_id, det.input_format))

        gr.api(score, api_name="score")
        gr.api(score_thread, api_name="score_thread")

    return demo


def _model_tab(meta: dict[str, Any], runtime: dict[str, Any]) -> None:
    test = meta.get("test") or {}
    overall = test.get("overall") or {
        k: meta.get(k) for k in ("accuracy", "f1", "precision", "recall")
    }
    label = (
        "held-out test split"
        if test
        else "validation split (v1 model: also used for checkpoint selection)"
    )
    gr.HTML(f'<div class="tns-section">Metrics · {label}</div>' + ui.metric_cards(overall))
    with gr.Row():
        cm = test.get("confusion_matrix") or meta.get("confusion_matrix")
        if cm:
            gr.Plot(charts.confusion(cm), show_label=False)
        fig = charts.per_source(test.get("per_source") or {})
        if fig is not None:
            gr.Plot(fig, show_label=False)
    fig = charts.reliability(test.get("calibration") or {})
    if fig is not None:
        gr.Plot(fig, show_label=False)
    gr.HTML(ui.kv_table("⚙ Model", ui.model_rows(meta, runtime)))


def _api_docs(model_id: str, input_format: str) -> str:
    no_ctx = (
        '{"text": "", "text_pair": "I love Mondays."}'
        if input_format == "always_pair"
        else '"I love Mondays."'
    )
    return f"""
### Python client (this Space)

```python
from gradio_client import Client

client = Client("AK-Rahul/totally-not-sarcastic")
client.predict("Oh wonderful, only delayed by four hours.", "How was the flight?", api_name="/score")
client.predict(["My laptop died.", "Wow, perfect timing."], api_name="/score_thread")
```

### Library (calibrated, batched, explainable)

```bash
uv add git+https://github.com/ak-rahul/totally-not-sarcastic
```

```python
from sarcasm import SarcasmDetector

det = SarcasmDetector.from_pretrained("{model_id}")
det.predict("Oh wonderful, only delayed by four hours.", context="How was the flight?")
det.predict_thread(["My laptop died.", "Wow, perfect timing."])
det.explain("I absolutely love Mondays.")
```

### CLI

```bash
uv run sarcasm predict "I absolutely love Mondays." --explain
uv run sarcasm batch comments.csv scored.csv --text-col text --context-col context
```

### Plain transformers

```python
from transformers import pipeline

clf = pipeline("text-classification", model="{model_id}")
clf({no_ctx})
clf({{"text": "How was the flight?", "text_pair": "Oh wonderful, only delayed by four hours."}})
```
"""
