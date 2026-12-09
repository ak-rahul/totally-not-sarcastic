"""Inference: load a trained model and score messages, threads and batches."""

from __future__ import annotations

import json
import logging
import os
import warnings
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sarcasm.config import DEFAULT_MODEL_REPO
from sarcasm.text import INPUT_FORMATS, LEGACY_INPUT_FORMAT, clean, encode

log = logging.getLogger(__name__)

META_FILENAME = "training_meta.json"


def fp32_kwargs() -> dict[str, Any]:
    """``from_pretrained`` kwargs that load weights in float32.

    transformers 5 loads in the checkpoint's dtype by default; DeBERTa-v3 is
    stored in fp16, and fp16 master weights neither learn at lr 2e-5 nor stay
    finite.
    """
    import transformers

    version = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    key = "dtype" if version >= (4, 56) else "torch_dtype"
    return {key: torch.float32}


@dataclass(frozen=True)
class Band:
    """Intensity band for a sarcasm probability."""

    min_p: float
    emoji: str
    name: str
    color: str

    @property
    def label(self) -> str:
        return f"{self.emoji} {self.name}"


BANDS: tuple[Band, ...] = (
    Band(0.92, "🔥", "Scorching", "#ef4444"),
    Band(0.78, "😬", "High Sarcasm", "#f97316"),
    Band(0.58, "🤔", "Moderate", "#eab308"),
    Band(0.42, "😐", "Borderline", "#94a3b8"),
    Band(0.22, "🙂", "Probably Sincere", "#4ade80"),
    Band(0.0, "✅", "Clearly Sincere", "#34d399"),
)


def band_for(p_sarcastic: float) -> Band:
    for band in BANDS:
        if p_sarcastic >= band.min_p:
            return band
    return BANDS[-1]


@dataclass(frozen=True)
class Prediction:
    text: str
    context: str
    p_sarcastic: float
    threshold: float

    @property
    def is_sarcastic(self) -> bool:
        return self.p_sarcastic >= self.threshold

    @property
    def label(self) -> str:
        return "sarcastic" if self.is_sarcastic else "not_sarcastic"

    @property
    def confidence(self) -> float:
        return self.p_sarcastic if self.is_sarcastic else 1.0 - self.p_sarcastic

    @property
    def band(self) -> Band:
        return band_for(self.p_sarcastic)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out.update(
            label=self.label,
            is_sarcastic=self.is_sarcastic,
            confidence=round(self.confidence, 4),
            intensity=self.band.label,
        )
        out["p_sarcastic"] = round(self.p_sarcastic, 4)
        return out


def load_meta(model_path: str, revision: str | None = None) -> dict[str, Any]:
    """Read training_meta.json from a local model dir or a Hub repo; {} if absent."""
    local = Path(model_path) / META_FILENAME
    if local.is_file():
        return json.loads(local.read_text(encoding="utf-8"))
    if Path(model_path).is_dir():
        return {}
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(model_path, META_FILENAME, revision=revision)
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:  # offline, private repo, file missing
        log.warning("no %s for %s (%s)", META_FILENAME, model_path, exc)
        return {}


def quantize_dynamic(model: torch.nn.Module) -> torch.nn.Module:
    """int8 dynamic quantization of Linear layers for faster CPU inference."""
    try:
        from torch.ao.quantization import quantize_dynamic as _qd

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # torch.ao deprecation notices
            return _qd(model, {torch.nn.Linear}, dtype=torch.qint8)
    except Exception as exc:
        log.warning("dynamic quantization unavailable, using fp32 (%s)", exc)
        return model


class SarcasmDetector:
    """Wraps a sequence-classification model trained by ``sarcasm train``.

    Applies the model's recorded input format, temperature (calibration) and
    decision threshold, all read from ``training_meta.json``.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        meta: dict[str, Any] | None = None,
        *,
        device: str | torch.device | None = None,
        source: str = "",
        cache_size: int = 512,
    ) -> None:
        self.meta = dict(meta or {})
        self.tokenizer = tokenizer
        self.device = torch.device(device) if device else _default_device()
        self.model = model.to(self.device).eval()
        self.source = source
        self.input_format = self.meta.get("input_format", LEGACY_INPUT_FORMAT)
        if self.input_format not in INPUT_FORMATS:
            raise ValueError(f"model metadata has unknown input_format {self.input_format!r}")
        self.max_length = int(self.meta.get("max_len") or self.meta.get("max_length") or 128)
        self.temperature = float(self.meta.get("temperature", 1.0)) or 1.0
        self.threshold = float(self.meta.get("threshold", 0.5))
        self._cache: OrderedDict[tuple[str, str], float] = OrderedDict()
        self._cache_size = cache_size

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | os.PathLike[str] = DEFAULT_MODEL_REPO,
        *,
        device: str | None = None,
        quantize: bool | None = None,
        revision: str | None = None,
    ) -> SarcasmDetector:
        """Load from a local directory or a Hugging Face Hub repo id.

        ``quantize=None`` reads the ``SARCASM_QUANTIZE`` environment variable
        (``1`` = int8 dynamic quantization on CPU: ~2.5x faster, measured
        ~0.6 pt lower accuracy on the v1 model). Off by default.
        """
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_path = str(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path, revision=revision)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_path, revision=revision, **fp32_kwargs()
        )
        meta = load_meta(model_path, revision=revision)
        dev = torch.device(device) if device else _default_device()
        if quantize is None:
            quantize = os.environ.get("SARCASM_QUANTIZE", "0") == "1"
        if quantize and dev.type == "cpu":
            model = quantize_dynamic(model)
            meta.setdefault("runtime", {})["quantized"] = True
        return cls(model, tokenizer, meta, device=dev, source=model_path)

    # ── scoring ──────────────────────────────────────────────────────────────
    @torch.inference_mode()
    def _logits(self, contexts: Sequence[str], responses: Sequence[str]) -> np.ndarray:
        enc = encode(
            self.tokenizer,
            contexts,
            responses,
            input_format=self.input_format,
            max_length=self.max_length,
        )
        features = [{k: enc[k][i] for k in enc} for i in range(len(responses))]
        batch = self.tokenizer.pad(features, return_tensors="pt")
        batch = {k: v.to(self.device) for k, v in batch.items()}
        return self.model(**batch).logits.float().cpu().numpy()

    def logits(
        self,
        responses: Sequence[str],
        contexts: Sequence[str] | None = None,
        *,
        batch_size: int = 32,
    ) -> np.ndarray:
        """Raw (uncalibrated) logits, shape (N, 2). Inputs are cleaned first."""
        responses = [clean(r) for r in responses]
        contexts = [clean(c) for c in contexts] if contexts is not None else [""] * len(responses)
        if len(contexts) != len(responses):
            raise ValueError(f"{len(contexts)} contexts for {len(responses)} responses")
        if not responses:
            return np.empty((0, 2), dtype=np.float32)
        chunks = [
            self._logits(contexts[i : i + batch_size], responses[i : i + batch_size])
            for i in range(0, len(responses), batch_size)
        ]
        return np.concatenate(chunks, axis=0)

    def probabilities(
        self,
        responses: Sequence[str],
        contexts: Sequence[str] | None = None,
        *,
        batch_size: int = 32,
    ) -> np.ndarray:
        """Calibrated P(sarcastic) for each response."""
        logits = self.logits(responses, contexts, batch_size=batch_size)
        if len(logits) == 0:
            return np.empty(0, dtype=np.float64)
        return _softmax(logits.astype(np.float64) / self.temperature)[:, 1]

    def _cached_probability(self, context: str, text: str) -> float:
        key = (context, text)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        p = float(self.probabilities([text], [context])[0])
        self._cache[key] = p
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return p

    def predict(
        self, text: str, context: str = "", *, threshold: float | None = None
    ) -> Prediction:
        text, context = (text or "").strip(), (context or "").strip()
        if not text:
            raise ValueError("text is empty")
        p = self._cached_probability(context, text)
        return Prediction(text, context, p, self.threshold if threshold is None else threshold)

    def predict_batch(
        self,
        texts: Sequence[str],
        contexts: Sequence[str] | None = None,
        *,
        threshold: float | None = None,
        batch_size: int = 32,
    ) -> list[Prediction]:
        texts = [(t or "").strip() for t in texts]
        ctxs = [(c or "").strip() for c in contexts] if contexts is not None else [""] * len(texts)
        probs = self.probabilities(texts, ctxs, batch_size=batch_size)
        thr = self.threshold if threshold is None else threshold
        return [Prediction(t, c, float(p), thr) for t, c, p in zip(texts, ctxs, probs, strict=True)]

    def predict_thread(
        self, turns: Sequence[str], *, threshold: float | None = None
    ) -> list[Prediction]:
        """Score a conversation; each turn uses the previous turn as context."""
        turns = [t.strip() for t in turns if t and t.strip()]
        contexts = ["", *turns[:-1]]
        return self.predict_batch(turns, contexts, threshold=threshold)

    def explain(
        self,
        text: str,
        context: str = "",
        *,
        method: str = "occlusion",
        num_features: int = 12,
        num_samples: int = 300,
        seed: int = 0,
    ) -> list[tuple[str, float]]:
        """Word attributions for P(sarcastic), over the response only.

        ``method="occlusion"`` (default): drop each word in turn and record how
        much P(sarcastic) falls; one batched pass of N+1 inputs, fast on CPU.
        ``method="lime"``: LIME with ``num_samples`` perturbations; slower,
        captures word interactions.

        The context is held fixed and encoded exactly like at training time.
        Positive weight = pushes towards sarcastic.
        """
        context = (context or "").strip()
        if method == "occlusion":
            return self._explain_occlusion(text, context, num_features)
        if method != "lime":
            raise ValueError(f"unknown method {method!r}; use 'occlusion' or 'lime'")
        from lime.lime_text import LimeTextExplainer

        def classifier(samples: list[str]) -> np.ndarray:
            # Short messages have few distinct word subsets: score each once.
            unique = list(dict.fromkeys(samples))
            p_unique = self.probabilities(unique, [context] * len(unique), batch_size=64)
            lookup = dict(zip(unique, p_unique, strict=True))
            p = np.array([lookup[s] for s in samples])
            return np.stack([1 - p, p], axis=1)

        explainer = LimeTextExplainer(class_names=["sincere", "sarcastic"], random_state=seed)
        exp = explainer.explain_instance(
            clean(text),
            classifier,
            num_features=num_features,
            num_samples=num_samples,
            labels=(1,),
        )
        return [(str(w), float(v)) for w, v in exp.as_list(label=1)]

    def _explain_occlusion(
        self, text: str, context: str, num_features: int
    ) -> list[tuple[str, float]]:
        words = clean(text).split()
        if not words:
            return []
        variants = [" ".join(words)] + [
            " ".join(words[:i] + words[i + 1 :]) for i in range(len(words))
        ]
        p = self.probabilities(variants, [context] * len(variants), batch_size=64)
        scores = [(w, float(p[0] - p[i + 1])) for i, w in enumerate(words)]
        return sorted(scores, key=lambda x: abs(x[1]), reverse=True)[:num_features]


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
