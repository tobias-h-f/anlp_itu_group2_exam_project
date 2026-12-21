"""Social-media specific processing: pseudonymisation and splits."""

from __future__ import annotations

import hashlib
import re

from nerproj.data.schema import Example

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_URL = re.compile(r"\b(?:https?://|www\.)\S+")
_USER = re.compile(r"(?<![\w@./])(?:/?u/[\w-]+|@[\w.-]*\w)")


def pseudonymise(text: str) -> str:
    """Replace e-mails, URLs and user handles with placeholders. Names in text are kept."""
    text = _EMAIL.sub("<EMAIL>", text)
    text = _URL.sub("<URL>", text)
    return _USER.sub("<USER>", text)


def split_social(
    examples: list[Example], gold_ids: set[str], silver_eval_fraction: float, seed: int
) -> dict[str, list[Example]]:
    """Deterministic train/silver_eval split by hashed id; hand-labelled ids are removed."""
    out: dict[str, list[Example]] = {"train": [], "silver_eval": []}
    for ex in examples:
        if ex.id in gold_ids:
            continue
        h = int.from_bytes(hashlib.sha256(f"{seed}:{ex.id}".encode()).digest()[:8], "big")
        out["silver_eval" if h / 2**64 < silver_eval_fraction else "train"].append(ex)
    return out
