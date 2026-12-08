"""Metrics, temperature calibration, threshold tuning and evaluation reports."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def classification_metrics(
    labels: Sequence[int], probs: Sequence[float], threshold: float = 0.5
) -> dict[str, float]:
    """Accuracy, precision, recall, F1 (sarcastic = positive) and ROC-AUC."""
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

    y = np.asarray(labels, dtype=int)
    p = np.asarray(probs, dtype=float)
    pred = (p >= threshold).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "n": len(y),
    }
    out["roc_auc"] = float(roc_auc_score(y, p)) if len(set(y.tolist())) == 2 else float("nan")
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}


def fit_temperature(logits: np.ndarray, labels: Sequence[int], max_iter: int = 200) -> float:
    """Temperature scaling (Guo et al., 2017): one scalar T minimising NLL on held-out logits."""
    import torch

    x = torch.as_tensor(np.asarray(logits), dtype=torch.float64)
    y = torch.as_tensor(np.asarray(labels), dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)
    nll = torch.nn.CrossEntropyLoss()

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = nll(x / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    t = float(log_t.exp().item())
    return round(min(max(t, 0.05), 20.0), 4)


def best_threshold(
    labels: Sequence[int], probs: Sequence[float], lo: float = 0.2, hi: float = 0.8
) -> float:
    """Decision threshold in [lo, hi] that maximises F1; ties go to the one nearest 0.5."""
    from sklearn.metrics import f1_score

    y = np.asarray(labels, dtype=int)
    p = np.asarray(probs, dtype=float)
    grid = np.round(np.arange(lo, hi + 1e-9, 0.01), 2)
    scores = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
    best = max(scores)
    candidates = [t for t, s in zip(grid, scores, strict=True) if s >= best - 1e-9]
    return float(min(candidates, key=lambda t: abs(t - 0.5)))


def calibration(labels: Sequence[int], probs: Sequence[float], n_bins: int = 10) -> dict[str, Any]:
    """Expected calibration error and reliability-diagram bins for P(sarcastic)."""
    y = np.asarray(labels, dtype=float)
    p = np.asarray(probs, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    bins, ece = [], 0.0
    for b in range(n_bins):
        mask = idx == b
        if not mask.any():
            continue
        conf, acc, count = float(p[mask].mean()), float(y[mask].mean()), int(mask.sum())
        ece += count / len(p) * abs(conf - acc)
        bins.append(
            {
                "lo": round(float(edges[b]), 2),
                "hi": round(float(edges[b + 1]), 2),
                "mean_p": round(conf, 4),
                "frac_sarcastic": round(acc, 4),
                "count": count,
            }
        )
    return {"ece": round(ece, 4), "bins": bins}


def confusion(labels: Sequence[int], probs: Sequence[float], threshold: float) -> list[list[int]]:
    from sklearn.metrics import confusion_matrix

    pred = (np.asarray(probs) >= threshold).astype(int)
    return confusion_matrix(np.asarray(labels), pred, labels=[0, 1]).tolist()


def report(
    logits: np.ndarray,
    labels: Sequence[int],
    sources: Sequence[str],
    *,
    temperature: float = 1.0,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Full evaluation of one split: overall + per-source metrics, confusion, calibration."""
    y = np.asarray(labels, dtype=int)
    src = np.asarray(sources)
    raw = softmax(np.asarray(logits))[:, 1]
    cal = softmax(np.asarray(logits) / temperature)[:, 1]
    per_source = {
        str(s): classification_metrics(y[src == s], cal[src == s], threshold)
        for s in sorted(set(src.tolist()))
    }
    return {
        "overall": classification_metrics(y, cal, threshold),
        "overall_at_0.5": classification_metrics(y, cal, 0.5),
        "per_source": per_source,
        "confusion_matrix": confusion(y, cal, threshold),
        "calibration": {
            "uncalibrated": calibration(y, raw),
            "calibrated": calibration(y, cal),
        },
    }
