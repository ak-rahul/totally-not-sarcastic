import numpy as np
import pandas as pd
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
