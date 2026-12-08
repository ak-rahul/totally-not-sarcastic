from __future__ import annotations

import pytest

TINY = "hf-internal-testing/tiny-random-RobertaForSequenceClassification"


@pytest.fixture(scope="session")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TINY)


@pytest.fixture(scope="session")
def tiny_model():
    import torch
    from transformers import AutoModelForSequenceClassification

    torch.manual_seed(0)
    return AutoModelForSequenceClassification.from_pretrained(TINY, num_labels=2)


@pytest.fixture
def make_detector(tiny_model, tokenizer):
    from sarcasm.inference import SarcasmDetector

    def _make(**meta):
        return SarcasmDetector(tiny_model, tokenizer, meta, device="cpu", source="tiny")

    return _make


@pytest.fixture
def detector(make_detector):
    return make_detector(input_format="pair_or_single", temperature=1.0, threshold=0.5)
