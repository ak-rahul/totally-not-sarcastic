"""Dataset loading, cleaning, de-duplication, balancing and splitting.

Every row has four columns: ``response`` (text to classify), ``context``
(parent message, may be empty), ``label`` (1 = sarcastic) and ``source``.
"""

from __future__ import annotations

import glob
import logging
import os
import zipfile
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from sarcasm.config import DataConfig
from sarcasm.text import clean

log = logging.getLogger(__name__)

COLUMNS = ["response", "context", "label", "source"]
REDDIT_CSV = "train-balanced-sarcasm.csv"


# ── loaders ──────────────────────────────────────────────────────────────────
def _maybe_mount_drive(paths: list[str]) -> None:
    if not any(p.startswith("/content/drive") for p in paths):
        return
    if os.path.exists("/content/drive/MyDrive"):
        return
    try:
        from google.colab import drive  # type: ignore[import-not-found]

        drive.mount("/content/drive", force_remount=False)
    except Exception:
        pass


def _find_reddit_file(cfg: DataConfig) -> str:
    _maybe_mount_drive(cfg.reddit_paths)
    for path in cfg.reddit_paths:
        if os.path.exists(path):
            return path
    # Kaggle notebook with danofer/sarcasm attached as an input dataset.
    hits = glob.glob(os.path.join("/kaggle/input", "**", REDDIT_CSV), recursive=True)
    if hits:
        return hits[0]
    try:
        import kagglehub

        root = kagglehub.dataset_download("danofer/sarcasm")
        hits = glob.glob(os.path.join(root, "**", REDDIT_CSV), recursive=True)
        if hits:
            return hits[0]
    except Exception as exc:
        log.warning("kagglehub download failed: %s", exc)
    raise FileNotFoundError(
        "Reddit SARC not found. Put danofer-sarcasm.zip or train-balanced-sarcasm.csv at one of "
        f"{cfg.reddit_paths}, or configure Kaggle credentials for kagglehub."
    )


def load_reddit(cfg: DataConfig, seed: int) -> pd.DataFrame:
    path = _find_reddit_file(cfg)
    usecols = ["label", "comment", "parent_comment"]
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            name = next((n for n in names if REDDIT_CSV in n.lower()), names[0])
            with zf.open(name) as fh:
                df = pd.read_csv(fh, usecols=usecols)
    else:
        df = pd.read_csv(path, usecols=usecols)
    n = min(cfg.reddit_rows, len(df))
    df = df.sample(n=n, random_state=seed)  # random, not the first N rows
    return pd.DataFrame(
        {
            "response": df["comment"],
            "context": df["parent_comment"],
            "label": df["label"],
            "source": "reddit",
        }
    )


def load_tweet_eval(cfg: DataConfig, seed: int) -> pd.DataFrame:
    from datasets import load_dataset

    # train+validation only: the official test split stays untouched so it can
    # be used as an external benchmark.
    last: Exception | None = None
    for name in ("cardiffnlp/tweet_eval", "tweet_eval"):
        try:
            ds = load_dataset(name, "irony", split="train+validation")
            return pd.DataFrame(
                {
                    "response": ds["text"],
                    "context": "",
                    "label": ds["label"],
                    "source": "tweet_eval",
                }
            )
        except Exception as exc:
            last = exc
    raise RuntimeError(f"TweetEval irony unavailable: {last}")


def load_headlines(cfg: DataConfig, seed: int) -> pd.DataFrame:
    from datasets import load_dataset

    last: Exception | None = None
    for name in ("raquiba/Sarcasm_News_Headline", "jakehobbs/sarcasm"):
        try:
            ds = load_dataset(name, split="train")
            cols = ds.column_names
            text_col = next(c for c in cols if "headline" in c.lower() or "text" in c.lower())
            label_col = next(c for c in cols if "sarc" in c.lower() or "label" in c.lower())
            return pd.DataFrame(
                {
                    "response": ds[text_col],
                    "context": "",
                    "label": [int(x) for x in ds[label_col]],
                    "source": "headlines",
                }
            )
        except Exception as exc:
            last = exc
    raise RuntimeError(f"news headlines dataset unavailable: {last}")


def load_figlang(cfg: DataConfig, seed: int) -> pd.DataFrame:
    """FigLang 2020 shared task (Reddit + Twitter), with conversation context.

    Context is the conversation thread; the last turn is the message replied
    to, which is what the model's single context slot represents.
    """
    from datasets import load_dataset

    repo = "tasksource/figlang2020-sarcasm"
    files = [
        "sarcasm_detection_shared_task_reddit_training.jsonl",
        "sarcasm_detection_shared_task_twitter_training.jsonl",
    ]
    ds = load_dataset(repo, data_files={"train": files}, split="train")
    return pd.DataFrame(
        {
            "response": ds["response"],
            "context": [c[-1] if c else "" for c in ds["context"]],
            "label": [1 if lbl == "SARCASM" else 0 for lbl in ds["label"]],
            "source": "figlang2020",
        }
    )


def load_isarcasm(cfg: DataConfig, seed: int) -> pd.DataFrame:
    """iSarcasmEval 2022 task A (English): sarcasm labelled by the authors themselves."""
    from datasets import load_dataset

    ds = load_dataset("viethq1906/isarcasm_2022_taskA_En", split="train+validation")
    return pd.DataFrame(
        {
            "response": ds["sentence"],
            "context": "",
            "label": [int(x) for x in ds["sentiment"]],
            "source": "isarcasm",
        }
    )


def load_epic(cfg: DataConfig, seed: int) -> pd.DataFrame:
    """EPIC irony corpus: Reddit/Twitter replies with parent post, ~5 annotators each.

    Labels are a majority vote per message; ties are dropped.
    """
    from datasets import load_dataset

    df = load_dataset("CreativeLang/EPIC_Irony", split="train").to_pandas()
    df = df[df["Language_instance"].fillna("en") == "en"]
    df["vote"] = (df["label"] == "iro").astype(int)
    agg = df.groupby("id_original").agg(
        response=("text", "first"),
        context=("parent_text", "first"),
        votes=("vote", "mean"),
    )
    agg = agg[agg["votes"] != 0.5]
    return pd.DataFrame(
        {
            "response": agg["response"].to_numpy(),
            "context": agg["context"].to_numpy(),
            "label": (agg["votes"] > 0.5).astype(int).to_numpy(),
            "source": "epic",
        }
    )


LOADERS: dict[str, Callable[[DataConfig, int], pd.DataFrame]] = {
    "reddit": load_reddit,
    "tweet_eval": load_tweet_eval,
    "headlines": load_headlines,
    "figlang2020": load_figlang,
    "isarcasm": load_isarcasm,
    "epic": load_epic,
}


def load_sources(cfg: DataConfig, seed: int = 42) -> pd.DataFrame:
    frames = []
    for name in cfg.sources:
        if name not in LOADERS:
            raise ValueError(f"unknown source {name!r}; known: {sorted(LOADERS)}")
        try:
            df = LOADERS[name](cfg, seed)
        except Exception as exc:
            log.warning("skipping source %s: %s", name, exc)
            continue
        if cfg.max_rows_per_source:
            df = df.sample(n=min(cfg.max_rows_per_source, len(df)), random_state=seed)
        log.info("loaded %s: %d rows", name, len(df))
        frames.append(df[COLUMNS])
    if not frames:
        raise RuntimeError("no dataset could be loaded; check paths and network access")
    return pd.concat(frames, ignore_index=True)


# ── preparation ──────────────────────────────────────────────────────────────
def prepare(df: pd.DataFrame, *, balance: bool = True, seed: int = 42) -> pd.DataFrame:
    """Clean text, drop empties, de-duplicate and (optionally) balance classes.

    Exact duplicates of (context, response) keep one row; duplicates whose
    labels disagree are dropped entirely, since they can only teach noise.
    """
    df = df.copy()
    df["response"] = df["response"].map(clean)
    df["context"] = df["context"].fillna("").map(clean)
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1]) & (df["response"] != "")]

    key = ["context", "response"]
    n_labels = df.groupby(key)["label"].transform("nunique")
    conflicting = int((n_labels > 1).sum())
    df = df[n_labels == 1].drop_duplicates(subset=key)
    if conflicting:
        log.info("dropped %d rows with conflicting duplicate labels", conflicting)

    if balance:
        n = int(df["label"].value_counts().min())
        df = df.groupby("label", group_keys=False).sample(n=n, random_state=seed)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def split(
    df: pd.DataFrame, *, val_size: float, test_size: float, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train/val/test split by (source, label).

    Validation picks the checkpoint, temperature and threshold; test is touched
    once, for the reported numbers.
    """
    from sklearn.model_selection import train_test_split

    strata = df["source"] + ":" + df["label"].astype(str)
    holdout = val_size + test_size
    train, rest = train_test_split(df, test_size=holdout, random_state=seed, stratify=strata)
    rest_strata = rest["source"] + ":" + rest["label"].astype(str)
    val, test = train_test_split(
        rest, test_size=test_size / holdout, random_state=seed, stratify=rest_strata
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def upsample(df: pd.DataFrame, factors: dict[str, float], seed: int = 42) -> pd.DataFrame:
    """Repeat each listed source's rows ``factor`` times (fractions sample the rest).

    Small sources (isarcasm, epic) are otherwise swamped by reddit. Apply to the
    training split only, so validation and test keep their natural mix.
    """
    if not factors:
        return df
    unknown = set(factors) - set(LOADERS)
    if unknown:
        raise ValueError(f"unknown source in upsample: {sorted(unknown)}")
    extra = []
    for name, factor in factors.items():
        if factor < 1:
            raise ValueError(f"upsample factor must be >= 1, got {name}={factor}")
        rows = df[df["source"] == name]
        whole, frac = divmod(float(factor), 1)
        extra += [rows] * (int(whole) - 1)
        if frac:
            extra.append(rows.sample(frac=frac, random_state=seed))
    out = pd.concat([df, *extra], ignore_index=True)
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)


def summarize(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Row, sarcastic and with-context counts per source (plus 'all')."""
    out: dict[str, dict[str, int]] = {}
    for name, g in [*df.groupby("source"), ("all", df)]:
        out[str(name)] = {
            "rows": len(g),
            "sarcastic": int(g["label"].sum()),
            "with_context": int((g["context"] != "").sum()),
        }
    return out


def save_splits(splits: dict[str, pd.DataFrame], out_dir: str | Path) -> None:
    out = Path(out_dir) / "data"
    out.mkdir(parents=True, exist_ok=True)
    for name, df in splits.items():
        df.to_csv(out / f"{name}.csv", index=False)
