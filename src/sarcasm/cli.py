"""Command line: ``sarcasm train | predict | thread | batch | evaluate | serve | hub``.

Short aliases: ``p`` (predict), ``ui`` (serve), ``eval`` (evaluate),
``hub card`` (refresh-card), ``hub deploy`` (deploy-space).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from sarcasm.config import DEFAULT_MODEL_REPO, DEFAULT_SPACE_REPO


def _model_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--model",
        default=os.environ.get("SARCASM_MODEL", DEFAULT_MODEL_REPO),
        help="Hub repo id or local directory (default: $SARCASM_MODEL or %(default)s)",
    )
    p.add_argument("--device", default=None, help="cpu, cuda, cuda:0 … (default: auto)")
    p.add_argument(
        "--quantize",
        action="store_true",
        help="int8 dynamic quantization on CPU (faster, slightly less accurate)",
    )


def _detector(args: argparse.Namespace):
    from sarcasm.inference import SarcasmDetector

    return SarcasmDetector.from_pretrained(
        args.model, device=args.device, quantize=True if args.quantize else None
    )


def resolve_config(name: str) -> str:
    """A YAML path, or a bare name such as ``deberta-v3-base`` looked up in ``configs/``."""
    if os.path.isfile(name):
        return name
    stem = name.removesuffix(".yaml")
    for root in (Path.cwd(), Path(__file__).resolve().parents[2]):
        path = root / "configs" / f"{stem}.yaml"
        if path.is_file():
            return str(path)
    raise SystemExit(f"config {name!r} not found (try roberta-base, deberta-v3-base or smoke)")


def parse_set(item: str) -> tuple[str, object]:
    """``key=value`` -> (key, YAML-parsed value), e.g. ``max_length=256``, ``data.balance=false``."""
    import yaml

    key, sep, value = item.partition("=")
    if not sep or not key:
        raise SystemExit(f"--set expects key=value, got {item!r}")
    parsed = yaml.safe_load(value)
    if isinstance(parsed, str):  # YAML 1.1 reads "3e-5" as a string
        with contextlib.suppress(ValueError):
            parsed = float(parsed)
    return key.strip(), parsed


def cmd_train(args: argparse.Namespace) -> int:
    from sarcasm.config import TrainConfig
    from sarcasm.train import train

    sets = dict(parse_set(item) for item in args.set or [])
    cfg = TrainConfig.from_yaml(
        resolve_config(args.config_opt or args.config),
        **sets,
        model_name=args.model_name,
        output_dir=args.output_dir,
        epochs=args.epochs,
        hub_repo=args.hub_repo,
        **{"data.max_rows_per_source": args.max_rows},
    )
    out = train(cfg, push=args.push, resume=args.resume)
    print(f"saved to {out}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    det = _detector(args)
    pred = det.predict(args.text, args.context, threshold=args.threshold)
    result = pred.to_dict()
    if args.explain:
        result["explanation"] = det.explain(
            args.text, args.context, method="lime" if args.lime else "occlusion"
        )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"{pred.band.label}  P(sarcastic)={pred.p_sarcastic:.1%}  -> {pred.label}")
        for word, weight in result.get("explanation", []):
            print(f"  {weight:+.3f}  {word}")
    return 0


def cmd_thread(args: argparse.Namespace) -> int:
    with open(args.file, encoding="utf-8") if args.file != "-" else sys.stdin as fh:
        turns = [line.strip() for line in fh if line.strip()]
    det = _detector(args)
    for i, pred in enumerate(det.predict_thread(turns, threshold=args.threshold), 1):
        print(f"{i:>3}. {pred.p_sarcastic:6.1%}  {pred.band.emoji}  {pred.text}")
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    import pandas as pd

    df = pd.read_csv(args.input)
    if args.text_col not in df.columns:
        raise SystemExit(f"column {args.text_col!r} not in {list(df.columns)}")
    texts = df[args.text_col].fillna("").astype(str).tolist()
    ctxs = (
        df[args.context_col].fillna("").astype(str).tolist()
        if args.context_col in df.columns
        else None
    )
    det = _detector(args)
    preds = det.predict_batch(texts, ctxs, threshold=args.threshold, batch_size=args.batch_size)
    df["p_sarcastic"] = [round(p.p_sarcastic, 4) for p in preds]
    df["label"] = [p.label for p in preds]
    df["intensity"] = [p.band.label for p in preds]
    df.to_csv(args.output, index=False)
    print(f"{len(df)} rows -> {args.output}  ({sum(p.is_sarcastic for p in preds)} sarcastic)")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    import pandas as pd

    from sarcasm import evaluate as ev

    df = pd.read_csv(args.data).fillna({"context": ""})
    if "source" not in df.columns:
        df["source"] = "data"
    det = _detector(args)
    logits = det.logits(df["response"].astype(str).tolist(), df["context"].astype(str).tolist())
    rep = ev.report(
        logits,
        df["label"].astype(int).tolist(),
        df["source"].astype(str).tolist(),
        temperature=det.temperature,
        threshold=det.threshold if args.threshold is None else args.threshold,
    )
    print(
        json.dumps(
            rep if args.full else {"overall": rep["overall"], "per_source": rep["per_source"]},
            indent=2,
        )
    )
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from sarcasm.app import build_demo, launch_kwargs

    if args.model:
        os.environ["SARCASM_MODEL"] = args.model
    demo = build_demo()
    demo.queue(default_concurrency_limit=4).launch(
        share=args.share, server_name=args.host, server_port=args.port, **launch_kwargs()
    )
    return 0


def cmd_hub(args: argparse.Namespace) -> int:
    from sarcasm import hub

    if args.hub_cmd in ("refresh-card", "card"):
        files = hub.refresh_model_card(args.repo, dry_run=args.dry_run)
        if args.dry_run:
            print(files["README.md"])
        print(
            ("would update " if args.dry_run else "updated ") + f"{args.repo}: {', '.join(files)}"
        )
    elif args.hub_cmd in ("deploy-space", "deploy"):
        print(hub.deploy_space(args.space, dry_run=args.dry_run))
    elif args.hub_cmd == "push":
        print(hub.push_model(args.folder, args.repo))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sarcasm", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="fine-tune, calibrate, evaluate and save a model")
    t.add_argument(
        "config",
        nargs="?",
        default="roberta-base",
        help="config name in configs/ or a YAML path (default: %(default)s)",
    )
    t.add_argument("--config", dest="config_opt", help=argparse.SUPPRESS)
    t.add_argument("--push", action="store_true", help="push to hub_repo when done")
    t.add_argument(
        "--resume", action="store_true", help="continue from the last checkpoint in output-dir"
    )
    t.add_argument("--model-name")
    t.add_argument("--output-dir")
    t.add_argument("--epochs", type=int)
    t.add_argument("--hub-repo")
    t.add_argument("--max-rows", type=int, help="cap rows per source (quick runs)")
    t.add_argument(
        "-s",
        "--set",
        action="append",
        metavar="KEY=VALUE",
        help="override any config key, e.g. -s max_length=256 -s lr=3e-5 (repeatable)",
    )
    t.set_defaults(func=cmd_train)

    pr = sub.add_parser("predict", aliases=["p"], help="score one message")
    pr.add_argument("text")
    pr.add_argument("-c", "--context", default="")
    pr.add_argument("--threshold", type=float)
    pr.add_argument("--explain", action="store_true", help="word attributions (occlusion)")
    pr.add_argument("--lime", action="store_true", help="use LIME for --explain (slower)")
    pr.add_argument("--json", action="store_true")
    _model_arg(pr)
    pr.set_defaults(func=cmd_predict)

    th = sub.add_parser("thread", help="score a conversation, one turn per line")
    th.add_argument("file", help="text file, or - for stdin")
    th.add_argument("--threshold", type=float)
    _model_arg(th)
    th.set_defaults(func=cmd_thread)

    b = sub.add_parser("batch", help="score a CSV file")
    b.add_argument("input")
    b.add_argument("output")
    b.add_argument("--text-col", default="text")
    b.add_argument("--context-col", default="context")
    b.add_argument("--threshold", type=float)
    b.add_argument("--batch-size", type=int, default=32)
    _model_arg(b)
    b.set_defaults(func=cmd_batch)

    e = sub.add_parser(
        "evaluate",
        aliases=["eval"],
        help="metrics on a labelled CSV (response, context, label[, source])",
    )
    e.add_argument("data")
    e.add_argument("--threshold", type=float)
    e.add_argument("--full", action="store_true", help="include confusion matrix and calibration")
    _model_arg(e)
    e.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("serve", aliases=["ui"], help="run the Gradio dashboard")
    s.add_argument("--model", default=None)
    s.add_argument("--host", default=None)
    s.add_argument("--port", type=int, default=None)
    s.add_argument("--share", action="store_true")
    s.set_defaults(func=cmd_serve)

    h = sub.add_parser("hub", help="Hugging Face Hub maintenance")
    hs = h.add_subparsers(dest="hub_cmd", required=True)
    rc = hs.add_parser(
        "refresh-card", aliases=["card"], help="add model card + labels to the deployed model"
    )
    rc.add_argument("--repo", default=DEFAULT_MODEL_REPO)
    rc.add_argument("--dry-run", action="store_true")
    ds = hs.add_parser("deploy-space", aliases=["deploy"], help="upload the dashboard to the Space")
    ds.add_argument("--space", default=DEFAULT_SPACE_REPO)
    ds.add_argument("--dry-run", action="store_true", help="only stage files locally")
    pu = hs.add_parser("push", help="upload a trained model folder")
    pu.add_argument("folder")
    pu.add_argument("--repo", default=DEFAULT_MODEL_REPO)
    h.set_defaults(func=cmd_hub)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    # Band labels are emoji; Windows pipes default to cp1252, which cannot encode them.
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose or args.cmd == "train" else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy in ("httpx", "httpx2", "urllib3", "huggingface_hub", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
