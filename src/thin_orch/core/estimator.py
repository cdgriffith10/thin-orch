"""Calibrated token estimator (2.39 chars/token OLS + 1,590 flat vision tokens/image)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

DEFAULT_CHARS_PER_TOKEN = 2.39
DEFAULT_IMAGE_FLAT_TOKENS = 1590

DATA_IMAGE_URI_RX = re.compile(
    r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=_\-\s]+",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TokenEstimate:
    """Estimated token footprint separating text density from normalized vision blocks."""

    tokens: int
    text_chars: int
    image_count: int
    raw_chars: int


def _extract_from_value(
    val: Any,
    text_parts: list[str],
    state: dict[str, int],
) -> None:
    if val is None:
        return
    if isinstance(val, str):
        state["raw_chars"] += len(val)
        matches = DATA_IMAGE_URI_RX.findall(val)
        if matches:
            state["images"] += len(matches)
            cleaned = DATA_IMAGE_URI_RX.sub("", val)
            if cleaned:
                text_parts.append(cleaned)
        else:
            text_parts.append(val)
        return
    if isinstance(val, (int, float, bool)):
        s = str(val)
        state["raw_chars"] += len(s)
        text_parts.append(s)
        return
    if isinstance(val, list):
        for item in val:
            _extract_from_value(item, text_parts, state)
        return
    if isinstance(val, dict):
        btype = str(val.get("type") or "").lower()
        # Anthropic: {"type": "image", "source": {"type": "base64", "data": "..."}}
        if btype == "image":
            src = val.get("source")
            state["raw_chars"] += len(json.dumps(val, ensure_ascii=False, default=str))
            if isinstance(src, dict) or "data" in val:
                state["images"] += 1
                return
        # OpenAI / Codex: {"type": "image_url", ...} or {"type": "input_image", ...}
        if btype in ("image_url", "input_image"):
            state["raw_chars"] += len(json.dumps(val, ensure_ascii=False, default=str))
            state["images"] += 1
            return
        # Generic nested dict: inspect values (skip raw base64 fields if media_type is image/*)
        media_type = str(val.get("media_type") or val.get("mime_type") or "").lower()
        if media_type.startswith("image/") and isinstance(val.get("data"), str):
            state["raw_chars"] += len(val["data"])
            state["images"] += 1
            return
        for k, v in val.items():
            # Preserve structured field keys lightly for JSON-like outputs
            if k in ("type", "role"):
                continue
            _extract_from_value(v, text_parts, state)
        return
    s = str(val)
    state["raw_chars"] += len(s)
    text_parts.append(s)


def extract_text_and_images(payload: Any) -> tuple[str, int, int]:
    """Return (non_image_text, image_count, raw_char_count) without counting base64 image payloads."""
    text_parts: list[str] = []
    state = {"images": 0, "raw_chars": 0}
    _extract_from_value(payload, text_parts, state)
    combined = "\n".join(p for p in text_parts if p)
    return combined, state["images"], state["raw_chars"]


def estimate_tokens(
    payload: Any,
    *,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
    image_flat_tokens: int = DEFAULT_IMAGE_FLAT_TOKENS,
) -> TokenEstimate:
    """Estimate tokens using calibrated 2.39 chars/token and flat 1,590 tokens per image."""
    text, image_count, raw_chars = extract_text_and_images(payload)
    text_chars = len(text)
    cpt = max(0.5, float(chars_per_token))
    text_tokens = round(text_chars / cpt) if text_chars > 0 else 0
    total_tokens = text_tokens + (image_count * int(image_flat_tokens))
    return TokenEstimate(
        tokens=total_tokens,
        text_chars=text_chars,
        image_count=image_count,
        raw_chars=raw_chars,
    )
