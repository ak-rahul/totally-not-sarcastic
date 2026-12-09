"""Fine-tune a transformer for sarcasm detection, evaluate, calibrate and save."""

from __future__ import annotations

import inspect
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from sarcasm import data as data_mod
from sarcasm import evaluate as ev
from sarcasm.config import ID2LABEL, LABEL2ID, TrainConfig
from sarcasm.inference import META_FILENAME, fp32_kwargs
from sarcasm.text import encode

log = logging.getLogger(__name__)


def resolve_precision(cfg: TrainConfig) -> str:
    import torch

    if cfg.precision != "auto":
        return cfg.precision
    if not torch.cuda.is_available():
        return "fp32"
    # Native bf16 needs Ampere (sm80+). Recent torch reports bf16 as supported on
    # T4s via emulation, which runs at fp32 speed; fp16 is much faster there.
    if torch.cuda.get_device_capability()[0] >= 8:
        return "bf16"
    # DeBERTa-v3 overflows in fp16, so it trains in fp32 on T4s.
    return "fp32" if "deberta" in cfg.model_name.lower() else "fp16"


def accumulation_steps(cfg: TrainConfig, n_devices: int) -> int:
    """Gradient accumulation that reaches ``cfg.global_batch`` on ``n_devices`` GPUs."""
    if not cfg.global_batch:
        return cfg.gradient_accumulation
    per_step = cfg.batch_size * n_devices
    if cfg.global_batch % per_step:
        raise ValueError(
            f"global_batch {cfg.global_batch} is not a multiple of "
            f"batch_size {cfg.batch_size} x {n_devices} GPU(s)"
        )
    return cfg.global_batch // per_step


def _training_args(**kwargs: Any) -> Any:
    """TrainingArguments across transformers 4.x and 5.x."""
    from transformers import TrainingArguments

    params = inspect.signature(TrainingArguments.__init__).parameters
    if "train_sampling_strategy" not in params and kwargs.pop("train_sampling_strategy", None):
        kwargs["group_by_length"] = True
    if "eval_strategy" not in params:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    return TrainingArguments(**{k: v for k, v in kwargs.items() if k in params})


def _to_dataset(df: Any, tokenizer: Any, cfg: TrainConfig) -> Any:
    from datasets import Dataset

    ds = Dataset.from_pandas(df[["context", "response", "label"]], preserve_index=False)

    def tok(batch: dict[str, list]) -> dict[str, list]:
        enc = encode(
            tokenizer,
            batch["context"],
            batch["response"],
            input_format=cfg.input_format,
            max_length=cfg.max_length,
        )
        enc["labels"] = batch["label"]
        enc["length"] = [len(x) for x in enc["input_ids"]]
        return enc

    return ds.map(tok, batched=True, remove_columns=ds.column_names, desc="tokenize")


class DivergenceError(RuntimeError):
    """Training produced NaN/inf gradients; more steps would only waste GPU time."""


def check_finite(logs: dict[str, Any]) -> None:
    """Raise DivergenceError if a training log line shows NaN/inf gradients."""
    value = logs.get("grad_norm")
    if value is None:
        return
    try:
        finite = np.isfinite(float(value))
    except (TypeError, ValueError):
        return
    if not finite:
        raise DivergenceError(
            f"gradients became {value} at epoch {logs.get('epoch')}; "
            "try a lower lr, more warmup or another precision"
        )


def predict_logits(trainer: Any, ds: Any) -> np.ndarray:
    """Logits for ``ds`` in dataset order.

    ``trainer.predict`` reuses the length-grouped sampler for evaluation
    (transformers 5), which shuffles rows; labels and sources from the
    DataFrame would then no longer line up with the predictions.
    """
    import torch
    from torch.utils.data import DataLoader

    cols = [c for c in ("labels", "length") if c in ds.column_names]
    loader = DataLoader(
        ds.remove_columns(cols),
        batch_size=trainer.args.per_device_eval_batch_size,
        collate_fn=trainer.data_collator,
        shuffle=False,
    )
    model = trainer.model.eval()
    device = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out.append(model(**batch).logits.float().cpu())
    return torch.cat(out).numpy()


def train(cfg: TrainConfig, *, push: bool = False, resume: bool = False) -> Path:
    """Run the full pipeline and return the output directory.

    ``resume`` continues from the newest checkpoint in ``<output_dir>/checkpoints``
    when there is one (the data split is rebuilt identically from the seed).
    """
    import torch
    import transformers
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        EarlyStoppingCallback,
        Trainer,
        TrainerCallback,
        set_seed,
    )
    from transformers.trainer_utils import get_last_checkpoint

    from sarcasm.model_card import render

    class _StopOnNaN(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            check_finite(logs or {})

    set_seed(cfg.seed)
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── data ────────────────────────────────────────────────────────────────
    raw = data_mod.load_sources(cfg.data, seed=cfg.seed)
    df = data_mod.prepare(raw, balance=cfg.data.balance, seed=cfg.seed)
    train_df, val_df, test_df = data_mod.split(
        df, val_size=cfg.data.val_size, test_size=cfg.data.test_size, seed=cfg.seed
    )
    data_mod.save_splits({"train": train_df, "val": val_df, "test": test_df}, out)
    train_df = data_mod.upsample(train_df, cfg.data.upsample, seed=cfg.seed)
    log.info("train=%d val=%d test=%d", len(train_df), len(val_df), len(test_df))

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    train_ds = _to_dataset(train_df, tokenizer, cfg)
    val_ds = _to_dataset(val_df, tokenizer, cfg)
    test_ds = _to_dataset(test_df, tokenizer, cfg)

    # ── model ───────────────────────────────────────────────────────────────
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID, **fp32_kwargs()
    )
    precision = resolve_precision(cfg)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    # Trainer splits each batch over all visible GPUs (e.g. Kaggle T4 x2).
    n_devices = max(1, torch.cuda.device_count())
    accum = accumulation_steps(cfg, n_devices)
    global_batch = cfg.batch_size * n_devices * accum
    steps_per_epoch = max(1, len(train_ds) // global_batch)
    warmup_steps = int(steps_per_epoch * cfg.epochs * cfg.warmup_ratio)

    def compute_metrics(pred: Any) -> dict[str, float]:
        probs = ev.softmax(pred.predictions)[:, 1]
        m = ev.classification_metrics(pred.label_ids, probs)
        return {k: v for k, v in m.items() if k != "n"}

    args = _training_args(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        gradient_accumulation_steps=accum,
        learning_rate=cfg.lr,
        weight_decay=cfg.weight_decay,
        warmup_steps=warmup_steps,
        lr_scheduler_type=cfg.scheduler,
        max_grad_norm=cfg.grad_clip,
        label_smoothing_factor=cfg.label_smoothing,
        fp16=precision == "fp16",
        bf16=precision == "bf16",
        eval_strategy="steps" if cfg.eval_steps else "epoch",
        save_strategy="steps" if cfg.eval_steps else "epoch",
        **({"eval_steps": cfg.eval_steps, "save_steps": cfg.eval_steps} if cfg.eval_steps else {}),
        logging_steps=50,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        train_sampling_strategy="group_by_length",
        length_column_name="length",
        report_to="none",
        seed=cfg.seed,
        dataloader_num_workers=2 if torch.cuda.is_available() else 0,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience),
            _StopOnNaN(),
        ],
    )
    log.info(
        "training %s (%.0fM params, %s, batch %d = %d x %d GPU x %d accumulation)",
        cfg.model_name,
        n_params,
        precision,
        global_batch,
        cfg.batch_size,
        n_devices,
        accum,
    )
    last = (
        get_last_checkpoint(args.output_dir) if resume and os.path.isdir(args.output_dir) else None
    )
    if last:
        log.info("resuming from %s", last)
    t0 = time.time()
    trainer.train(resume_from_checkpoint=last)
    runtime = time.time() - t0

    # ── calibrate on validation, report on test ─────────────────────────────
    val_logits = predict_logits(trainer, val_ds)
    temperature = ev.fit_temperature(val_logits, val_df["label"].tolist())
    val_probs = ev.softmax(val_logits / temperature)[:, 1]
    threshold = ev.best_threshold(val_df["label"].tolist(), val_probs)

    test_logits = predict_logits(trainer, test_ds)
    test_report = ev.report(
        test_logits,
        test_df["label"].tolist(),
        test_df["source"].tolist(),
        temperature=temperature,
        threshold=threshold,
    )
    val_report = ev.report(
        val_logits,
        val_df["label"].tolist(),
        val_df["source"].tolist(),
        temperature=temperature,
        threshold=threshold,
    )
    overall = test_report["overall"]
    log.info("test: %s", json.dumps(overall))

    # ── save ────────────────────────────────────────────────────────────────
    trainer.save_model(str(out))
    tokenizer.save_pretrained(str(out))
    meta = {
        "schema_version": 2,
        "model_name": cfg.model_name,
        "input_format": cfg.input_format,
        "max_len": cfg.max_length,
        "temperature": temperature,
        "threshold": threshold,
        # Top-level headline numbers (held-out test, tuned threshold); kept
        # for compatibility with v1 consumers of this file.
        "accuracy": overall["accuracy"],
        "f1": overall["f1"],
        "precision": overall["precision"],
        "recall": overall["recall"],
        "roc_auc": overall["roc_auc"],
        "confusion_matrix": test_report["confusion_matrix"],
        "test": test_report,
        "val": val_report,
        "data": {
            "train": data_mod.summarize(train_df),
            "val": data_mod.summarize(val_df),
            "test": data_mod.summarize(test_df),
        },
        "epochs": cfg.epochs,
        "epochs_run": round(float(trainer.state.epoch or 0), 2),
        "lr": cfg.lr,
        "batch": global_batch,
        "n_devices": n_devices,
        "label_smooth": cfg.label_smoothing,
        "precision_str": precision,
        "n_params_M": round(n_params, 1),
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "test_samples": len(test_df),
        "total_samples": len(df),
        "has_context": int((df["context"] != "").sum()),
        "train_runtime_s": round(runtime, 1),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"transformers": transformers.__version__, "torch": torch.__version__},
        "config": cfg.to_dict(),
    }
    (out / META_FILENAME).write_text(json.dumps(_jsonable(meta), indent=2), encoding="utf-8")
    repo_id = cfg.hub_repo or out.name
    (out / "README.md").write_text(render(meta, repo_id), encoding="utf-8")
    log.info("saved to %s", out)

    if push:
        if not cfg.hub_repo:
            raise ValueError("--push needs hub_repo in the config")
        from sarcasm.hub import push_model

        url = push_model(
            out, cfg.hub_repo, message=f"Train {cfg.model_name}: test F1 {overall['f1']}"
        )
        log.info("pushed to %s", url)
    return out


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float) and np.isnan(obj):
        return None
    return obj
