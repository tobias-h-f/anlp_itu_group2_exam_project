"""Unified example format shared by every step (GLiNER training format + metadata)."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

Span = tuple[int, int, str]
"""(start_token, end_token_inclusive, label)."""


@dataclass
class Example:
    id: str
    source: str
    lang: str
    tokens: list[str]
    spans: list[Span] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "id": self.id,
            "source": self.source,
            "lang": self.lang,
            "tokenized_text": self.tokens,
            "ner": [[s, e, label] for s, e, label in self.spans],
        }

    @classmethod
    def from_json(cls, d: dict) -> Example:
        return cls(
            id=str(d["id"]),
            source=d["source"],
            lang=d["lang"],
            tokens=list(d["tokenized_text"]),
            spans=[(int(s), int(e), str(label)) for s, e, label in d.get("ner", [])],
        )


def read_jsonl(path: Path) -> list[Example]:
    with Path(path).open(encoding="utf-8") as f:
        return [Example.from_json(json.loads(line)) for line in f if line.strip()]


def write_jsonl(path: Path, examples: Iterable[Example]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex.to_json(), ensure_ascii=False) + "\n")
            n += 1
    return n


def validate(ex: Example, labels: set[str]) -> None:
    """Raise ValueError if any span is out of range, inverted, or has an unknown label."""
    n = len(ex.tokens)
    for start, end, label in ex.spans:
        if not (0 <= start <= end < n):
            raise ValueError(f"{ex.id}: span ({start}, {end}) invalid for {n} tokens")
        if label not in labels:
            raise ValueError(f"{ex.id}: unknown label {label!r}")
