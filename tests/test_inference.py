import json

import numpy as np
import pytest
import torch

from sarcasm.inference import BANDS, Prediction, SarcasmDetector, band_for, load_meta
from sarcasm.text import ALWAYS_PAIR


def test_missing_meta_defaults_to_legacy_format(make_detector):
    det = make_detector()
    assert det.input_format == ALWAYS_PAIR
    assert det.temperature == 1.0
    assert det.threshold == 0.5


def test_unknown_format_rejected(make_detector):
    with pytest.raises(ValueError):
        make_detector(input_format="weird")


def test_probabilities_in_range_and_padding_invariant(detector):
    texts = [
        "short",
        "a much longer message that needs a lot more tokens than the first",
        "mid one",
    ]
    ctxs = ["", "context here", ""]
    batched = detector.probabilities(texts, ctxs)
    single = np.array(
        [detector.probabilities([t], [c])[0] for t, c in zip(texts, ctxs, strict=True)]
    )
    assert batched.shape == (3,)
    assert ((batched >= 0) & (batched <= 1)).all()
    np.testing.assert_allclose(batched, single, atol=1e-5)
    np.testing.assert_allclose(
        detector.probabilities(texts, ctxs, batch_size=1), batched, atol=1e-5
    )


def test_context_changes_score(detector):
    a = detector.probabilities(["sure, great idea"], [""])[0]
    b = detector.probabilities(["sure, great idea"], ["we should skip the deadline and nap"])[0]
    assert a != b


def test_temperature_softens(make_detector):
    sharp = make_detector(input_format="pair_or_single", temperature=0.05)
    soft = make_detector(input_format="pair_or_single", temperature=50.0)
    ps = sharp.probabilities(["hello there"])[0]
    pf = soft.probabilities(["hello there"])[0]
    assert abs(pf - 0.5) < abs(ps - 0.5) or ps == pf == 0.5


def test_predict_uses_threshold_and_cache(detector):
    pred = detector.predict("  what a lovely day  ", threshold=0.0)
    assert pred.text == "what a lovely day"
    assert pred.is_sarcastic and pred.label == "sarcastic"
    assert detector.predict("what a lovely day", threshold=1.0).label == "not_sarcastic"
    assert len(detector._cache) == 1
    with pytest.raises(ValueError):
        detector.predict("   ")


def test_predict_batch_and_thread(detector):
    preds = detector.predict_batch(["a", "b"], ["x", ""])
    assert [p.context for p in preds] == ["x", ""]
    thread = detector.predict_thread(["first", "", "second", "third"])
    assert [p.context for p in thread] == ["", "first", "second"]
    assert [p.text for p in thread] == ["first", "second", "third"]


def test_empty_batch(detector):
    assert detector.predict_batch([]) == []
    assert detector.logits([]).shape == (0, 2)


def test_explain_returns_words(detector):
    pytest.importorskip("lime")
    words = detector.explain(
        "oh great another monday morning", "how is your week", method="lime", num_samples=40
    )
    assert words and all(isinstance(w, str) and isinstance(v, float) for w, v in words)
    assert {w for w, _ in words} <= set(["oh", "great", "another", "monday", "morning"])


def test_prediction_to_dict_and_bands():
    p = Prediction("t", "", 0.95, 0.5)
    d = p.to_dict()
    assert d["label"] == "sarcastic" and d["intensity"].endswith("Scorching")
    assert band_for(0.0) is BANDS[-1]
    assert band_for(0.5).name == "Borderline"
    assert Prediction("t", "", 0.3, 0.5).confidence == pytest.approx(0.7)


def test_load_meta_local(tmp_path):
    assert load_meta(str(tmp_path)) == {}
    (tmp_path / "training_meta.json").write_text(json.dumps({"threshold": 0.4}))
    assert load_meta(str(tmp_path)) == {"threshold": 0.4}


def test_from_pretrained_local_roundtrip(tmp_path, tiny_model, tokenizer):
    tiny_model.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    (tmp_path / "training_meta.json").write_text(
        json.dumps({"input_format": "pair_or_single", "threshold": 0.42, "max_len": 64})
    )
    det = SarcasmDetector.from_pretrained(str(tmp_path), device="cpu", quantize=True)
    assert det.threshold == 0.42 and det.max_length == 64
    assert det.meta["runtime"]["quantized"] is True
    assert 0 <= det.predict("hi").p_sarcastic <= 1


def test_explain_occlusion(detector):
    words = detector.explain("oh great another monday", "ctx")
    assert sorted(w for w, _ in words) == sorted(["oh", "great", "another", "monday"])
    weights = [abs(v) for _, v in words]
    assert weights == sorted(weights, reverse=True)
    assert detector.explain("   ") == []
    with pytest.raises(ValueError):
        detector.explain("x", method="shap")


def test_fp16_checkpoint_loads_as_fp32(tiny_model, tokenizer, tmp_path):
    from sarcasm.inference import SarcasmDetector

    tiny_model.to(torch.float16).save_pretrained(tmp_path)
    tiny_model.to(torch.float32)
    tokenizer.save_pretrained(tmp_path)
    det = SarcasmDetector.from_pretrained(str(tmp_path), device="cpu")
    assert {p.dtype for p in det.model.parameters()} == {torch.float32}
