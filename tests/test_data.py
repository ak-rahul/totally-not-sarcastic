import pandas as pd
import pytest

from sarcasm import data
from sarcasm.config import DataConfig


def _df(rows):
    return pd.DataFrame(rows, columns=["response", "context", "label", "source"])


def test_prepare_cleans_dedups_and_drops_conflicts():
    df = _df(
        [
            ("Great, *another* meeting", "", 1, "a"),
            ("Great, another meeting", "", 1, "a"),  # duplicate after cleaning
            ("I love it", "ctx", 1, "a"),
            ("I love it", "ctx", 0, "b"),  # conflicting label -> both dropped
            ("", "", 0, "a"),  # empty -> dropped
            ("fine", None, "0", "a"),
            ("bad label", "", 7, "a"),
        ]
    )
    out = data.prepare(df, balance=False)
    assert sorted(out["response"]) == ["Great, another meeting", "fine"]
    assert out["label"].dtype.kind == "i"
    assert (out["context"] == "").all()


def test_prepare_balances_classes():
    df = _df([(f"s{i}", "", 1, "a") for i in range(10)] + [(f"n{i}", "", 0, "a") for i in range(4)])
    out = data.prepare(df, balance=True)
    assert out["label"].value_counts().to_dict() == {1: 4, 0: 4}


def test_split_is_disjoint_and_stratified():
    rows = [(f"{src}{i}", "", i % 2, src) for src in ("a", "b") for i in range(100)]
    train, val, test = data.split(_df(rows), val_size=0.1, test_size=0.1, seed=0)
    assert (len(train), len(val), len(test)) == (160, 20, 20)
    ids = [set(x["response"]) for x in (train, val, test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    for part in (val, test):
        assert part.groupby(["source", "label"]).size().min() == 5


def test_load_sources_skips_failures(monkeypatch):
    ok = _df([("x", "", 1, "ok")])

    def boom(cfg, seed):
        raise RuntimeError("offline")

    monkeypatch.setattr(data, "LOADERS", {"ok": lambda cfg, seed: ok, "bad": boom})
    out = data.load_sources(DataConfig(sources=["bad", "ok"]))
    assert list(out["source"]) == ["ok"]

    with pytest.raises(RuntimeError, match="no dataset"):
        data.load_sources(DataConfig(sources=["bad"]))
    with pytest.raises(ValueError, match="unknown source"):
        data.load_sources(DataConfig(sources=["nope"]))


def test_summarize():
    s = data.summarize(_df([("a", "c", 1, "x"), ("b", "", 0, "x"), ("c", "", 1, "y")]))
    assert s["all"] == {"rows": 3, "sarcastic": 2, "with_context": 1}
    assert s["x"]["with_context"] == 1


def test_upsample_repeats_only_listed_sources():
    df = pd.DataFrame(
        {
            "response": [f"r{i}" for i in range(6)],
            "context": "",
            "label": [0, 1] * 3,
            "source": ["reddit"] * 4 + ["epic"] * 2,
        }
    )
    out = data.upsample(df, {"epic": 2.5})
    counts = out["source"].value_counts()
    assert counts["reddit"] == 4
    assert counts["epic"] == 5
    assert data.upsample(df, {}) is df
    with pytest.raises(ValueError):
        data.upsample(df, {"nope": 2})
