import numpy as np

from sarcasm import evaluate as ev


def test_classification_metrics_perfect():
    m = ev.classification_metrics([0, 1, 1, 0], [0.1, 0.9, 0.8, 0.2])
    assert m["accuracy"] == m["f1"] == m["roc_auc"] == 1.0
    assert m["n"] == 4


def test_threshold_changes_predictions():
    labels, probs = [0, 1], [0.3, 0.4]
    assert ev.classification_metrics(labels, probs, 0.5)["recall"] == 0.0
    assert ev.classification_metrics(labels, probs, 0.35)["accuracy"] == 1.0


def test_fit_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    n = 4000
    true_logit = rng.normal(0, 1.5, n)
    p = 1 / (1 + np.exp(-true_logit))
    labels = (rng.random(n) < p).astype(int)
    # model is 3x overconfident
    logits = np.stack([np.zeros(n), 3 * true_logit], axis=1)
    t = ev.fit_temperature(logits, labels)
    assert 2.5 < t < 3.5


def test_best_threshold_prefers_point_five_on_ties():
    assert ev.best_threshold([0, 1], [0.1, 0.9]) == 0.5
    assert ev.best_threshold([0, 1, 1], [0.1, 0.3, 0.9]) <= 0.3


def test_calibration_bins_and_ece():
    c = ev.calibration([0, 0, 1, 1], [0.05, 0.05, 0.95, 0.95], n_bins=10)
    assert c["ece"] < 0.06
    assert sum(b["count"] for b in c["bins"]) == 4


def test_report_shapes():
    logits = np.array([[2.0, -2.0], [-1.0, 1.0], [0.0, 3.0], [1.0, 0.0]])
    rep = ev.report(logits, [0, 1, 1, 0], ["a", "a", "b", "b"], temperature=2.0, threshold=0.5)
    assert rep["overall"]["accuracy"] == 1.0
    assert set(rep["per_source"]) == {"a", "b"}
    assert rep["confusion_matrix"] == [[2, 0], [0, 2]]
    assert rep["calibration"]["calibrated"]["ece"] != rep["calibration"]["uncalibrated"]["ece"]
