"""Bundled templates for Antigravity, Claude Code, and OpenAI Codex."""
from __future__ import annotations

from pathlib import Path

TEMPLATES_DIR = Path(__file__).resolve().parent


def read_template(*parts: str) -> str:
    return (TEMPLATES_DIR.joinpath(*parts)).read_text(encoding="utf-8")
