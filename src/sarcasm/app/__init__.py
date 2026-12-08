"""Gradio dashboard. ``build_demo()`` returns the Blocks; ``launch_kwargs()`` its theme and CSS."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sarcasm.app.ui import build_demo, get_detector

_CSS = Path(__file__).with_name("theme.css")

# Gradio follows the OS colour scheme; the design is dark-only, so force it.
_FORCE_DARK = """
() => {
  if (!document.body.classList.contains('dark')) document.body.classList.add('dark');
}
"""


def launch_kwargs() -> dict[str, Any]:
    import gradio as gr

    theme = gr.themes.Base(
        primary_hue="indigo",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("DM Mono"), "ui-monospace", "monospace"],
        font_mono=[gr.themes.GoogleFont("DM Mono"), "ui-monospace", "monospace"],
    )
    return {"theme": theme, "css": _CSS.read_text(encoding="utf-8"), "js": _FORCE_DARK}


__all__ = ["build_demo", "get_detector", "launch_kwargs"]
