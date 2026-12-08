"""HTML fragments for the dashboard. All user text goes through html.escape."""

from __future__ import annotations

import math
from html import escape
from typing import Any

from sarcasm.inference import Prediction

SARC = "#f87171"
SINCERE = "#34d399"
ACCENT = "#818cf8"
MUTED = "#6b7280"


def notice(text: str, color: str = "#fbbf24") -> str:
    return (
        f'<div class="tns-notice" style="border-color:{color};color:{color}">{escape(text)}</div>'
    )


EMPTY_RESULT = '<div class="tns-empty">enter a message and hit <b>detect</b></div>'


def dial_svg(p: float, color: str, threshold: float = 0.5) -> str:
    """Semicircular gauge: 0% at the left, 100% at the right, tick at the threshold."""
    p = min(max(p, 0.0), 1.0)

    def point(frac: float, r: float) -> tuple[float, float]:
        a = math.radians(180 - frac * 180)
        return 100 + r * math.cos(a), 100 - r * math.sin(a)

    nx, ny = point(p, 72)
    tx1, ty1 = point(threshold, 66)
    tx2, ty2 = point(threshold, 94)
    arc = math.pi * 80
    return f"""<svg viewBox="0 0 200 116" role="img" aria-label="sarcasm probability {p:.0%}"
 class="tns-dial" xmlns="http://www.w3.org/2000/svg">
 <defs><linearGradient id="tnsg" x1="0%" x2="100%">
  <stop offset="0%" stop-color="{SINCERE}"/><stop offset="50%" stop-color="#eab308"/>
  <stop offset="100%" stop-color="#ef4444"/></linearGradient></defs>
 <path d="M 20 100 A 80 80 0 0 1 180 100" fill="none" stroke="#1e293b" stroke-width="14" stroke-linecap="round"/>
 <path d="M 20 100 A 80 80 0 0 1 180 100" fill="none" stroke="url(#tnsg)" stroke-width="14"
  stroke-linecap="round" stroke-dasharray="{arc:.1f}" stroke-dashoffset="{arc * (1 - p):.1f}"/>
 <line x1="{tx1:.1f}" y1="{ty1:.1f}" x2="{tx2:.1f}" y2="{ty2:.1f}" stroke="#e2e8f0"
  stroke-width="1.5" stroke-dasharray="2 2"><title>threshold {threshold:.2f}</title></line>
 <line x1="100" y1="100" x2="{nx:.1f}" y2="{ny:.1f}" stroke="{color}" stroke-width="3" stroke-linecap="round"/>
 <circle cx="100" cy="100" r="5" fill="{color}"/>
 <text x="100" y="86" text-anchor="middle" font-size="20" font-weight="800" fill="{color}">{p * 100:.0f}%</text>
 <text x="100" y="114" text-anchor="middle" font-size="7" fill="{MUTED}" letter-spacing="1">P(SARCASTIC)</text>
</svg>"""


def _bar(label: str, value: float, color: str) -> str:
    return (
        '<div class="tns-bar">'
        f'<span class="tns-bar-label">{label}</span>'
        f'<span class="tns-bar-track"><span style="width:{value * 100:.1f}%;background:{color}"></span></span>'
        f'<span class="tns-bar-value" style="color:{color}">{value * 100:.1f}%</span>'
        "</div>"
    )


def result_card(pred: Prediction) -> str:
    color = SARC if pred.is_sarcastic else SINCERE
    verdict = "Sarcastic 😏" if pred.is_sarcastic else "Not Sarcastic 🙂"
    band = pred.band
    ctx = escape(pred.context) if pred.context else '<i class="tns-dim">none</i>'
    return (
        f'<div class="tns-card" style="border-color:{color}">'
        f'<div class="tns-verdict" style="color:{color}">{verdict}</div>'
        f'<div class="tns-pill" style="color:{band.color};border-color:{band.color}55;'
        f'background:{band.color}18">{escape(band.label)}</div>'
        f'<div class="tns-dial-wrap">{dial_svg(pred.p_sarcastic, color, pred.threshold)}</div>'
        '<div class="tns-section">Breakdown</div>'
        + _bar("😏 Sarcastic", pred.p_sarcastic, SARC)
        + _bar("🙂 Sincere", 1 - pred.p_sarcastic, SINCERE)
        + f'<div class="tns-echo"><b>CTX</b> {ctx}<br><b>MSG</b> {escape(pred.text)}</div>'
        f'<div class="tns-foot">confidence {pred.confidence:.1%} · threshold {pred.threshold:.2f}</div>'
        "</div>"
    )


def header(meta: dict[str, Any], model_id: str) -> str:
    f1 = meta.get("f1")
    acc = meta.get("accuracy")
    split = "test" if "test" in meta else "val"
    stats = []
    if acc:
        stats.append(f'<span style="color:{SINCERE}">accuracy {acc * 100:.1f}%</span>')
    if f1:
        stats.append(f'<span style="color:{SARC}">F1 {f1 * 100:.1f}% ({split})</span>')
    parts = [
        f'<a href="https://huggingface.co/{escape(model_id)}" target="_blank">{escape(model_id)}</a>',
        escape(meta.get("model_name", "")),
        *stats,
        "LIME explainability",
    ]
    sep = '<span class="tns-sep">|</span>'
    return (
        '<div class="tns-header"><div class="tns-title">😏 totally<span>-</span>not-sarcastic</div>'
        f'<div class="tns-sub">{sep.join(p for p in parts if p)}</div></div>'
    )


def metric_cards(metrics: dict[str, Any]) -> str:
    cards = ""
    for name, key, color, icon in [
        ("Accuracy", "accuracy", ACCENT, "🎯"),
        ("F1", "f1", SARC, "⚡"),
        ("Precision", "precision", SINCERE, "🔍"),
        ("Recall", "recall", "#38bdf8", "📡"),
        ("ROC-AUC", "roc_auc", "#eab308", "📈"),
    ]:
        v = metrics.get(key)
        if not isinstance(v, (int, float)):
            continue
        cards += (
            f'<div class="tns-metric" style="border-top-color:{color}">'
            f'<div class="tns-metric-icon">{icon}</div>'
            f'<div class="tns-metric-value" style="color:{color}">{v * 100:.1f}<small>%</small></div>'
            f'<div class="tns-metric-name">{name}</div></div>'
        )
    return f'<div class="tns-metrics">{cards}</div>'


def kv_table(title: str, rows: list[tuple[str, Any]]) -> str:
    body = "".join(
        f"<tr><td>{escape(str(k))}</td><td>{escape(str(v))}</td></tr>"
        for k, v in rows
        if v not in (None, "")
    )
    return f'<div class="tns-panel"><div class="tns-section">{escape(title)}</div><table class="tns-kv">{body}</table></div>'


def model_rows(meta: dict[str, Any], runtime: dict[str, Any]) -> list[tuple[str, Any]]:
    cfg = meta.get("config") or {}
    data = (meta.get("data") or {}).get("train") or {}

    def fmt_int(x: Any) -> Any:
        return f"{x:,}" if isinstance(x, int) else x

    return [
        ("Base model", f"{meta.get('model_name', '—')} ({meta.get('n_params_M', '?')}M params)"),
        ("Input format", meta.get("input_format", "always_pair (v1)")),
        ("Max length", meta.get("max_len")),
        (
            "Training",
            f"{meta.get('epochs', '—')} epochs · lr {meta.get('lr', '—')} · batch {meta.get('batch', '—')}"
            f" · {cfg.get('scheduler', 'cosine')} schedule",
        ),
        (
            "Regularisation",
            f"label smoothing {meta.get('label_smooth', '—')} · weight decay {cfg.get('weight_decay', 0.01)}",
        ),
        ("Precision", meta.get("precision_str")),
        ("Checkpoint selection", "best validation F1, early stopping"),
        (
            "Calibration",
            f"temperature {meta['temperature']}" if "temperature" in meta else "none (v1 model)",
        ),
        ("Decision threshold", meta.get("threshold", 0.5)),
        (
            "Sources",
            ", ".join(k for k in data if k != "all")
            or ", ".join(map(str, meta.get("sources", []))),
        ),
        (
            "Samples (train / val / test)",
            " / ".join(
                fmt_int(meta.get(k, "—")) for k in ("train_samples", "val_samples", "test_samples")
            ),
        ),
        ("With context", fmt_int(meta.get("has_context"))),
        ("Trained", meta.get("trained_at")),
        ("Serving", ", ".join(f"{k}={v}" for k, v in runtime.items())),
    ]
