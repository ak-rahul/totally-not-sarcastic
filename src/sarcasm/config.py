"""Training configuration: a dataclass loaded from YAML, with CLI overrides."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from sarcasm.text import INPUT_FORMATS, PAIR_OR_SINGLE

DEFAULT_MODEL_REPO = "AK-Rahul/sarcasm-roberta"
DEFAULT_SPACE_REPO = "AK-Rahul/totally-not-sarcastic"

ID2LABEL = {0: "not_sarcastic", 1: "sarcastic"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}


@dataclass
class DataConfig:
    sources: list[str] = field(
        default_factory=lambda: [
            "reddit",
            "tweet_eval",
            "headlines",
            "figlang2020",
            "isarcasm",
            "epic",
        ]
    )
    # Reddit SARC (Kaggle danofer/sarcasm). First existing path wins; falls back to kagglehub.
    reddit_paths: list[str] = field(
        default_factory=lambda: [
            "data/raw/danofer-sarcasm.zip",
            "data/raw/train-balanced-sarcasm.csv",
            "/content/drive/MyDrive/danofer-sarcasm.zip",
        ]
    )
    reddit_rows: int = 90_000  # random sample size from the 1M-row file
    max_rows_per_source: int | None = None  # cap for smoke tests / CPU runs
    val_size: float = 0.10
    test_size: float = 0.10
    balance: bool = True
    # Repeat a source's training rows, e.g. {isarcasm: 3}. Val/test are untouched.
    upsample: dict[str, float] = field(default_factory=dict)


@dataclass
class TrainConfig:
    model_name: str = "roberta-base"
    input_format: str = PAIR_OR_SINGLE
    max_length: int = 128
    epochs: int = 3
    batch_size: int = 32
    eval_batch_size: int = 64
    gradient_accumulation: int = 1
    # Examples per optimizer step. When set, gradient_accumulation is derived from
    # the GPU count, so one GPU (Colab) and two (Kaggle) train the same model.
    global_batch: int | None = None
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    label_smoothing: float = 0.05
    grad_clip: float = 1.0
    scheduler: str = "cosine"
    precision: str = "auto"  # auto | fp16 | bf16 | fp32
    early_stopping_patience: int = 2
    # Evaluate + checkpoint every N optimizer steps instead of once per epoch, so a
    # dropped session (free Colab) loses at most N steps when resumed.
    eval_steps: int | None = None
    seed: int = 42
    output_dir: str = "outputs/sarcasm-roberta"
    hub_repo: str | None = DEFAULT_MODEL_REPO
    data: DataConfig = field(default_factory=DataConfig)

    def __post_init__(self) -> None:
        if isinstance(self.data, dict):
            self.data = DataConfig(**self.data)
        if self.input_format not in INPUT_FORMATS:
            raise ValueError(f"input_format must be one of {INPUT_FORMATS}")
        if self.precision not in {"auto", "fp16", "bf16", "fp32"}:
            raise ValueError("precision must be auto, fp16, bf16 or fp32")

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides: Any) -> TrainConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.from_dict(raw, **overrides)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], **overrides: Any) -> TrainConfig:
        raw = dict(raw)
        data = dict(raw.pop("data", {}) or {})
        for key, value in overrides.items():
            if value is None:
                continue
            if key.startswith("data."):
                data[key[5:]] = value
            else:
                raw[key] = value
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        data_known = {f.name for f in dataclasses.fields(DataConfig)}
        if set(data) - data_known:
            raise ValueError(f"unknown data config keys: {sorted(set(data) - data_known)}")
        return cls(**raw, data=DataConfig(**data))

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)
