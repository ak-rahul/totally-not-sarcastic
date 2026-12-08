"""Plotly figures for the dashboard (dark theme, shared layout)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import plotly.graph_objects as go

from sarcasm.inference import Prediction

BG = "#0d1117"
GRID = "#1e293b"
TEXT = "#94a3b8"
SARC = "#f87171"
SINCERE = "#34d399"
ACCENT = "#6366f1"
FONT = "DM Mono, ui-monospace, monospace"


def _layout(fig: go.Figure, title: str, height: int = 380, **kw: Any) -> go.Figure:
    fig.update_layout(
        title={"text": f"<b>{title}</b>", "font": {"family": FONT, "size": 13, "color": "#e2e8f0"}},
        height=height,
        plot_bgcolor=BG,
        paper_bgcolor=BG,
        font={"family": FONT, "size": 11, "color": TEXT},
        margin={"l": 10, "r": 30, "t": 50, "b": 10},
        **kw,
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig


def word_attribution(explanation: Sequence[tuple[str, float]]) -> go.Figure | None:
    if not explanation:
        return None
    words, weights = zip(*explanation, strict=True)
    peak = max(abs(w) for w in weights) or 1.0
    colors = [
        f"rgba({'248,113,113' if w > 0 else '52,211,153'},{min(1, abs(w) / peak * 0.85 + 0.15):.2f})"
        for w in weights
    ]
    fig = go.Figure(
        go.Bar(
            x=list(weights),
            y=list(words),
            orientation="h",
            marker={"color": colors},
            text=[f"{w:+.3f}" for w in weights],
            textposition="outside",
            hovertemplate="%{y}: %{x:+.3f}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", tickfont={"color": "#e2e8f0"})
    fig.update_xaxes(zeroline=True, zerolinewidth=2)
    return _layout(
        fig,
        "Word attribution · red → sarcastic, green → sincere",
        height=max(260, 28 * len(words) + 80),
    )


def thread_timeline(preds: Sequence[Prediction]) -> go.Figure | None:
    if not preds:
        return None
    xs = list(range(1, len(preds) + 1))
    ps = [p.p_sarcastic for p in preds]
    fig = go.Figure()
    fig.add_hline(y=preds[0].threshold, line_dash="dot", line_color="#e2e8f0", opacity=0.4)
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ps,
            mode="lines+markers",
            line={"color": ACCENT, "width": 2},
            marker={"size": 11, "color": [SARC if p.is_sarcastic else SINCERE for p in preds]},
            customdata=[p.text[:80] for p in preds],
            hovertemplate="turn %{x}: %{y:.0%}<br>%{customdata}<extra></extra>",
        )
    )
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    fig.update_xaxes(dtick=1, title="turn")
    return _layout(fig, "Sarcasm across the conversation", height=320, showlegend=False)


def confusion(cm: Sequence[Sequence[int]]) -> go.Figure:
    fig = go.Figure(
        go.Heatmap(
            z=cm,
            x=["Pred: sincere", "Pred: sarcastic"],
            y=["True: sincere", "True: sarcastic"],
            colorscale=[[0, "#080c14"], [0.4, "#312e81"], [1, SARC]],
            text=[[f"{v:,}" for v in row] for row in cm],
            texttemplate="<b>%{text}</b>",
            showscale=False,
        )
    )
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, "Confusion matrix")


def per_source(per_src: dict[str, dict[str, Any]]) -> go.Figure | None:
    if not per_src:
        return None
    names = list(per_src)
    fig = go.Figure()
    for key, color in [("accuracy", ACCENT), ("f1", SARC)]:
        fig.add_trace(
            go.Bar(
                name=key,
                x=names,
                y=[per_src[n].get(key) for n in names],
                marker_color=color,
                text=[f"{per_src[n].get(key, 0):.0%}" for n in names],
                textposition="outside",
                customdata=[per_src[n].get("n") for n in names],
                hovertemplate="%{x}: %{y:.1%} (n=%{customdata})<extra>" + key + "</extra>",
            )
        )
    fig.update_yaxes(range=[0, 1.1], tickformat=".0%")
    return _layout(
        fig, "Test metrics per source", barmode="group", legend={"orientation": "h", "y": -0.15}
    )


def reliability(calib: dict[str, Any]) -> go.Figure | None:
    if not calib:
        return None
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", line={"color": GRID, "dash": "dash"}, name="perfect"
        )
    )
    for key, color, name in [
        ("uncalibrated", "#eab308", "raw"),
        ("calibrated", ACCENT, "calibrated"),
    ]:
        c = calib.get(key) or {}
        bins = c.get("bins") or []
        if not bins:
            continue
        fig.add_trace(
            go.Scatter(
                x=[b["mean_p"] for b in bins],
                y=[b["frac_sarcastic"] for b in bins],
                mode="lines+markers",
                line={"color": color},
                name=f"{name} (ECE {c.get('ece', 0):.3f})",
                customdata=[b["count"] for b in bins],
                hovertemplate="predicted %{x:.0%} → actual %{y:.0%} (n=%{customdata})<extra></extra>",
            )
        )
    fig.update_xaxes(range=[0, 1], tickformat=".0%", title="predicted P(sarcastic)")
    fig.update_yaxes(range=[0, 1], tickformat=".0%", title="actual fraction sarcastic")
    return _layout(fig, "Calibration (test)", legend={"orientation": "h", "y": -0.25})
