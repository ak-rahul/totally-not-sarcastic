import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml

from sarcasm import cli, hub
from sarcasm.config import TrainConfig
from sarcasm.model_card import render

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def patched_detector(monkeypatch, detector):
    monkeypatch.setattr(cli, "_detector", lambda args: detector)
    return detector


def test_predict_json(patched_detector, capsys):
    assert cli.main(["predict", "Oh great", "-c", "rain again", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["context"] == "rain again" and 0 <= out["p_sarcastic"] <= 1


def test_short_aliases(patched_detector, capsys):
    assert cli.main(["p", "Oh great", "--json"]) == 0
    assert "p_sarcastic" in json.loads(capsys.readouterr().out)
    parser = cli.build_parser()
    assert parser.parse_args(["hub", "card"]).hub_cmd == "card"
    assert parser.parse_args(["hub", "deploy"]).hub_cmd == "deploy"


def test_resolve_config_by_name():
    assert Path(cli.resolve_config("smoke")).resolve() == ROOT / "configs" / "smoke.yaml"
    path = str(ROOT / "configs" / "smoke.yaml")
    assert cli.resolve_config(path) == path
    with pytest.raises(SystemExit):
        cli.resolve_config("no-such-config")


def test_batch_csv(patched_detector, tmp_path):
    src, dst = tmp_path / "in.csv", tmp_path / "out.csv"
    pd.DataFrame({"text": ["a", "b"], "context": ["", "x"]}).to_csv(src, index=False)
    cli.main(["batch", str(src), str(dst)])
    out = pd.read_csv(dst)
    assert list(out.columns) == ["text", "context", "p_sarcastic", "label", "intensity"]


def test_evaluate_csv(patched_detector, tmp_path, capsys):
    src = tmp_path / "test.csv"
    pd.DataFrame({"response": ["a", "b"], "context": ["", "x"], "label": [0, 1]}).to_csv(
        src, index=False
    )
    cli.main(["evaluate", str(src)])
    assert json.loads(capsys.readouterr().out)["overall"]["n"] == 2


def test_thread_file(patched_detector, tmp_path, capsys):
    f = tmp_path / "t.txt"
    f.write_text("one\n\ntwo\n", encoding="utf-8")
    cli.main(["thread", str(f)])
    assert len(capsys.readouterr().out.strip().splitlines()) == 2


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.yaml")), ids=lambda p: p.name)
def test_configs_load(path):
    cfg = TrainConfig.from_yaml(path)
    assert cfg.data.sources


def test_config_overrides_and_validation(tmp_path):
    cfg = TrainConfig.from_yaml(
        ROOT / "configs/roberta-base.yaml", epochs=1, **{"data.max_rows_per_source": 10}
    )
    assert cfg.epochs == 1 and cfg.data.max_rows_per_source == 10
    assert cfg.hub_repo == "AK-Rahul/sarcasm-roberta"  # default run upgrades the deployed model
    with pytest.raises(ValueError, match="unknown config"):
        TrainConfig.from_dict({"bogus": 1})


def _front_matter(card: str) -> dict:
    return yaml.safe_load(card.split("---\n")[1])


def test_model_card_v1_meta():
    card = render(
        {"model_name": "roberta-base", "f1": 0.8039, "accuracy": 0.8057}, "AK-Rahul/sarcasm-roberta"
    )
    fm = _front_matter(card)
    assert fm["pipeline_tag"] == "text-classification"
    assert "validation split" in card
    assert '"text": ""' in card  # legacy models need the empty first segment


def test_model_card_v2_meta():
    meta = {
        "model_name": "roberta-base",
        "input_format": "pair_or_single",
        "temperature": 1.2,
        "threshold": 0.46,
        "test": {
            "overall": {"accuracy": 0.8, "f1": 0.79},
            "per_source": {"reddit": {"n": 10, "accuracy": 0.7, "f1": 0.7}},
        },
        "data": {"train": {"reddit": {}, "epic": {}, "all": {}}},
    }
    card = render(meta, "u/m")
    assert "held-out test split" in card and "| reddit | 10 |" in card and "EPIC" in card


def test_stage_space(tmp_path):
    if shutil.which("uv") is None:
        pytest.skip("uv not on PATH")
    out = hub.stage_space(tmp_path)
    assert (out / "app.py").is_file() and (out / "src/sarcasm/app/theme.css").is_file()
    req = (out / "requirements.txt").read_text()
    assert "--extra-index-url https://download.pytorch.org/whl/cpu" in req
    assert "gradio==" in req and "lime==" in req
    assert not list(out.rglob("__pycache__"))
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "app_file: app.py" in readme


def test_space_sdk_version_matches_lock():
    gradio = pytest.importorskip("gradio")
    fm = _front_matter((ROOT / "deploy/space_README.md").read_text(encoding="utf-8"))
    assert fm["sdk_version"] == gradio.__version__


def test_train_set_overrides(monkeypatch):
    seen = {}

    def fake_train(cfg, push, resume):
        seen.update(cfg=cfg, resume=resume)
        return ROOT

    monkeypatch.setattr("sarcasm.train.train", fake_train)
    cli.main(
        ["train", "smoke", "-s", "max_length=256", "-s", "lr=3e-5", "-s", "data.balance=false"]
    )
    cfg = seen["cfg"]
    assert (cfg.max_length, cfg.lr, cfg.data.balance) == (256, 3e-5, False)
    assert seen["resume"] is False
    cli.main(["train", "smoke", "--resume", "-s", "eval_steps=200"])
    assert seen["resume"] is True and seen["cfg"].eval_steps == 200
    with pytest.raises(SystemExit):
        cli.parse_set("max_length")
