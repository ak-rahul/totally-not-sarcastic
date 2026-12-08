import pytest

gr = pytest.importorskip("gradio")

from sarcasm.app import build_demo, components, launch_kwargs  # noqa: E402
from sarcasm.inference import Prediction  # noqa: E402

XSS = '<img src=x onerror="alert(1)">'


def test_result_card_escapes_user_text():
    html = components.result_card(Prediction(XSS, XSS, 0.8, 0.5))
    assert "<img" not in html
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in html


def test_kv_table_and_notice_escape():
    assert "<script>" not in components.kv_table("t", [("k", "<script>")])
    assert "<b>" not in components.notice("<b>")


def test_dial_clamps():
    assert "100%" in components.dial_svg(1.7, "#fff")
    assert ">0%<" in components.dial_svg(-1, "#fff")


V2_META = {
    "input_format": "pair_or_single",
    "temperature": 1.3,
    "threshold": 0.47,
    "f1": 0.81,
    "accuracy": 0.82,
    "test": {
        "overall": {"accuracy": 0.82, "f1": 0.81, "precision": 0.8, "recall": 0.82, "roc_auc": 0.9},
        "per_source": {"reddit": {"accuracy": 0.75, "f1": 0.74, "n": 100}},
        "confusion_matrix": [[40, 10], [8, 42]],
        "calibration": {
            "uncalibrated": {
                "ece": 0.08,
                "bins": [{"mean_p": 0.2, "frac_sarcastic": 0.1, "count": 5}],
            },
            "calibrated": {
                "ece": 0.02,
                "bins": [{"mean_p": 0.2, "frac_sarcastic": 0.18, "count": 5}],
            },
        },
    },
}


def _fn(demo, name):
    for f in demo.fns.values():
        if f.api_name == name:
            return f.fn
    raise KeyError(name)


@pytest.mark.parametrize("meta", [{}, V2_META], ids=["v1-meta", "v2-meta"])
def test_demo_builds_and_api_works(make_detector, meta):
    det = make_detector(**meta)
    demo = build_demo(det)
    out = _fn(demo, "score")("Oh great, more rain", "How is the weather?")
    assert set(out) >= {"label", "p_sarcastic", "confidence", "intensity"}
    thread = _fn(demo, "score_thread")(["a", "b", "c"])
    assert [t["context"] for t in thread] == ["", "a", "b"]


def test_predict_handler_keeps_history_per_session(make_detector):
    demo = build_demo(make_detector())
    predict = next(f.fn for f in demo.fns.values() if f.fn.__name__ == "predict")
    html, fig, df, hist = predict("", "<b>sure</b>", 0.5, [])
    assert "&lt;b&gt;sure&lt;/b&gt;" in html and fig is None
    assert len(hist) == 1 and len(df) == 1
    _, _, _, hist2 = predict("", "again", 0.5, hist)
    assert len(hist2) == 2 and len(hist) == 1  # state copied, not mutated
    warn, *_ = predict("", "   ", 0.5, [])
    assert "Enter a message" in warn


def test_batch_handler_csv(make_detector, tmp_path):
    demo = build_demo(make_detector())
    batch = next(f.fn for f in demo.fns.values() if f.fn.__name__ == "batch")
    csv = tmp_path / "in.csv"
    csv.write_text("text,context\nhello,hi\n,skip\nworld,\n", encoding="utf-8")
    df, _, summary = batch("", "", str(csv), 0.5)
    assert list(df["message"]) == ["hello", "world"]
    assert list(df["context"]) == ["hi", ""]
    assert "2 messages" in summary


def test_launch_kwargs():
    kw = launch_kwargs()
    assert ".tns-card" in kw["css"] and "dark" in kw["js"]


def test_explain_handler(make_detector):
    pytest.importorskip("lime")
    demo = build_demo(make_detector())
    explain = next(f.fn for f in demo.fns.values() if f.fn.__name__ == "explain")
    assert explain("", "oh great", "off") is None
    assert explain("", "oh great another monday", "fast (occlusion)") is not None
    assert explain("", "oh great another monday", "LIME") is not None
