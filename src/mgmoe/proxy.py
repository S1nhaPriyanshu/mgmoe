"""OpenAI-compatible request/response helpers for MedGemma 2."""

from __future__ import annotations

import copy
import re
from typing import Any

# Gemma 4 / MedGemma 2 thinking tokens: <|channel>thought ... <channel|>
_THOUGHT_RE = re.compile(
    r"<\|channel>thought\b.*?<channel\|>\s*",
    flags=re.DOTALL,
)

MEDGEMMA_DEFAULTS: dict[str, Any] = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 64,
}


def extract_and_strip_thoughts(text: str) -> tuple[str, str]:
    """Split a model reply into ``(visible_answer, extracted_thought)``.

    Also handles unclosed ``<|channel>thought`` blocks if generation truncated.
    """
    thoughts: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        raw = match.group(0)
        inner = raw.removeprefix("<|channel>thought").strip()
        if inner.endswith("<channel|>"):
            inner = inner.removesuffix("<channel|>").strip()
        if inner:
            thoughts.append(inner)
        return ""

    visible = _THOUGHT_RE.sub(_collect, text)
    if "<|channel>thought" in visible:
        head, _, tail = visible.partition("<|channel>thought")
        visible = head
        if tail.strip():
            thoughts.append(tail.strip())

    return visible.strip(), "\n\n".join(thoughts).strip()


def sanitize_messages_for_multiturn(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return a copy of ``messages`` with prior assistant thought blocks stripped."""
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        item = copy.deepcopy(msg)
        if item.get("role") == "assistant" and isinstance(item.get("content"), str):
            visible, _ = extract_and_strip_thoughts(item["content"])
            item["content"] = visible
        cleaned.append(item)
    return cleaned


def prepare_chat_payload(
    payload: dict[str, Any],
    enable_thinking: bool = True,
) -> dict[str, Any]:
    """Apply MedGemma 2 sampling defaults and strip historical thought blocks."""
    out = copy.deepcopy(payload)
    if "messages" in out and isinstance(out["messages"], list):
        out["messages"] = sanitize_messages_for_multiturn(out["messages"])

    for key, default_val in MEDGEMMA_DEFAULTS.items():
        out.setdefault(key, default_val)

    if not enable_thinking:
        kwargs = dict(out.get("chat_template_kwargs") or {})
        kwargs.setdefault("enable_thinking", False)
        out["chat_template_kwargs"] = kwargs
    return out
