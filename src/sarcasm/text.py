"""Text cleaning and model-input encoding.

Every code path that feeds the model (training, evaluation, inference, LIME)
goes through :func:`encode`, so the input format the model was trained on is
the format it sees at inference time.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

# Input formats. Recorded in training_meta.json as "input_format".
PAIR_OR_SINGLE = "pair_or_single"
"""Context present -> (context, response) pair. No context -> response alone."""

ALWAYS_PAIR = "always_pair"
"""Every row is a pair; missing context becomes an empty first segment.

This is how v1 of the model (AK-Rahul/sarcasm-roberta, trained before the
input_format field existed) saw every example, so it is the default when a
model's metadata does not name a format.
"""

INPUT_FORMATS = (PAIR_OR_SINGLE, ALWAYS_PAIR)
LEGACY_INPUT_FORMAT = ALWAYS_PAIR

MAX_CHARS = 512

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MD_RE = re.compile(r"[*_~`>|#]")
_WS_RE = re.compile(r"\s+")


def clean(text: Any) -> str:
    """Normalise a raw comment: drop URLs and markdown symbols, collapse whitespace."""
    if not isinstance(text, str):
        return ""
    text = _URL_RE.sub("", text)
    text = _MD_RE.sub("", text)
    return _WS_RE.sub(" ", text).strip()[:MAX_CHARS]


def encode(
    tokenizer: Any,
    contexts: Sequence[str] | None,
    responses: Sequence[str],
    *,
    input_format: str,
    max_length: int,
) -> dict[str, list[list[int]]]:
    """Tokenize (context, response) rows without padding.

    Returns a dict of per-row lists (``input_ids``, ``attention_mask`` and,
    for models that use them, ``token_type_ids``). Pad with
    ``tokenizer.pad`` or a ``DataCollatorWithPadding``.
    """
    if input_format not in INPUT_FORMATS:
        raise ValueError(f"unknown input_format {input_format!r}; expected one of {INPUT_FORMATS}")
    responses = [r or "" for r in responses]
    n = len(responses)
    if contexts is None:
        contexts = [""] * n
    if len(contexts) != n:
        raise ValueError(f"{len(contexts)} contexts for {n} responses")
    contexts = [(c or "").strip() for c in contexts]

    if n == 0:
        return {"input_ids": [], "attention_mask": []}

    if input_format == ALWAYS_PAIR:
        return dict(
            tokenizer(
                text=contexts,
                text_pair=responses,
                truncation="longest_first",
                max_length=max_length,
            )
        )

    paired = [i for i, c in enumerate(contexts) if c]
    single = [i for i, c in enumerate(contexts) if not c]
    rows: list[dict[str, list[int]] | None] = [None] * n

    def scatter(indices: list[int], enc: Any) -> None:
        for j, i in enumerate(indices):
            rows[i] = {k: v[j] for k, v in enc.items()}

    if paired:
        scatter(
            paired,
            tokenizer(
                text=[contexts[i] for i in paired],
                text_pair=[responses[i] for i in paired],
                truncation="longest_first",
                max_length=max_length,
            ),
        )
    if single:
        scatter(
            single,
            tokenizer(
                text=[responses[i] for i in single],
                truncation=True,
                max_length=max_length,
            ),
        )

    keys = set.intersection(*(set(r) for r in rows if r is not None))
    return {k: [r[k] for r in rows if r is not None] for k in sorted(keys)}
