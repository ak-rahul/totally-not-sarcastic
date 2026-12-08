"""Hugging Face Spaces entry point for the totally-not-sarcastic dashboard.

Locally:  uv run sarcasm serve   (or: uv run python app.py)
Model:    $SARCASM_MODEL (default AK-Rahul/sarcasm-roberta)
"""

import sys
from pathlib import Path

# On Spaces the package is uploaded as ./src without being installed.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from sarcasm.app import build_demo, launch_kwargs

demo = build_demo()

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=4).launch(**launch_kwargs())
