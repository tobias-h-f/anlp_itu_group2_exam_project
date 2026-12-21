"""Prompt rendering and parsing of the LLM's JSON answer."""

from __future__ import annotations

import hashlib
import json
import re

from nerproj.config import LabelSet

_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def render_prompt(template: str, text: str, labels: LabelSet) -> str:
    label_lines = "\n".join(f"- {name}: {desc}" for name, desc in labels.labels.items())
    # str.replace, not str.format: templates contain literal JSON braces.
    return template.replace("{labels}", label_lines).replace("{text}", text)


def prompt_hash(template: str) -> str:
    return hashlib.sha256(template.encode("utf-8")).hexdigest()[:12]


def parse_response(raw: str) -> list[tuple[str, str]] | None:
    """Return [(entity_text, label), ...] or None if the answer is not the expected JSON."""
    m = _FENCE.match(raw)
    try:
        data = json.loads(m.group(1) if m else raw)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("entities"), list):
        return None
    out = []
    for ent in data["entities"]:
        if not (isinstance(ent, dict) and isinstance(ent.get("text"), str)
                and isinstance(ent.get("label"), str)):  # fmt: skip
            return None
        out.append((ent["text"], ent["label"]))
    return out
