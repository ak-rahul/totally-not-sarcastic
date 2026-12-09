import numpy as np
import pandas as pd
import pytest
import torch

from sarcasm import train as train_mod
from sarcasm.config import TrainConfig


def test_predict_logits_keeps_dataset_order(tiny_model, tokenizer, tmp_path):
    from transformers import DataCollatorWithPadding, Trainer

    words = "very " * 40
    df = pd.DataFrame(
        {
            "context": [""] * 24,
            "response": [f"row {i} " + words[: (i * 37) % 200] for i in range(24)],
            "label": [i % 2 for i in range(24)],
        }
    )
    cfg = TrainConfig(max_length=64)
    ds = train_mod._to_dataset(df, tokenizer, cfg)
    args = train_mod._training_args(
        output_dir=str(tmp_path),
        per_device_eval_batch_size=4,
        train_sampling_strategy="group_by_length",
        length_column_name="length",
        report_to="none",
        use_cpu=True,
    )
    trainer = Trainer(
        model=tiny_model,
        args=args,
        data_collator=DataCollatorWithPadding(tokenizer),
        processing_class=tokenizer,
    )

    got = train_mod.predict_logits(trainer, ds)

    tiny_model.eval()
    with torch.no_grad():
        want = np.concatenate(
            [
                tiny_model(
                    input_ids=torch.tensor([row["input_ids"]]),
                    attention_mask=torch.tensor([row["attention_mask"]]),
                ).logits.numpy()
                for row in ds
            ]
        )
    np.testing.assert_allclose(got, want, atol=1e-4)


def test_check_finite_stops_on_nan_gradients():
    train_mod.check_finite({"loss": 0.7, "grad_norm": 1.2})
    train_mod.check_finite({"eval_f1": 0.8})
    for bad in (float("nan"), "nan", float("inf")):
        try:
            train_mod.check_finite({"grad_norm": bad, "epoch": 0.27})
        except train_mod.DivergenceError:
            continue
        raise AssertionError(f"{bad!r} not caught")


def test_global_batch_sets_accumulation_from_gpu_count():
    cfg = TrainConfig(batch_size=16, global_batch=32)
    assert train_mod.accumulation_steps(cfg, 1) == 2  # Colab T4
    assert train_mod.accumulation_steps(cfg, 2) == 1  # Kaggle T4 x2
    assert train_mod.accumulation_steps(TrainConfig(gradient_accumulation=3), 2) == 3
    with pytest.raises(ValueError):
        train_mod.accumulation_steps(TrainConfig(batch_size=16, global_batch=40), 2)
