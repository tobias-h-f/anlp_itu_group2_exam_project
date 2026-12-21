"""Readers that turn each raw source format into unified Examples with OntoNotes labels."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from omegaconf import DictConfig

from nerproj.data.schema import Example, Span, validate
from nerproj.data.social import pseudonymise
from nerproj.data.tokenize import char_span_to_tokens, tokenize

ONTONOTES = {
    "PERSON", "NORP", "FAC", "ORG", "GPE", "LOC", "PRODUCT", "EVENT", "WORK_OF_ART",
    "LAW", "LANGUAGE", "DATE", "TIME", "PERCENT", "MONEY", "QUANTITY", "ORDINAL", "CARDINAL",
}  # fmt: skip


class _Mapper:
    def __init__(self, label_map: dict[str, str] | None):
        self.label_map = dict(label_map or {})
        self.dropped: Counter[str] = Counter()

    def map(self, spans: list[Span]) -> list[Span]:
        out = []
        for s, e, label in spans:
            target = self.label_map.get(label) if self.label_map else label
            if target is None:
                self.dropped[label] += 1
            else:
                out.append((s, e, target))
        return out


def _read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _bio_spans(tags: list[str]) -> list[Span]:
    spans, start, label = [], None, None
    for i, tag in enumerate([*tags, "O"]):
        prefix, _, name = tag.partition("-")
        if start is not None and (prefix != "I" or name != label):
            spans.append((start, i - 1, label))
            start = None
        if prefix == "B" or (prefix == "I" and start is None):
            start, label = i, name
    return spans


def _load_conll(path, source_id, split, ds, mapper, stats):
    examples, tokens, tags = [], [], []

    def flush():
        if tokens:
            n = len(examples)
            spans = mapper.map(_bio_spans(tags))
            examples.append(
                Example(f"{source_id}-{split}-{n}", source_id, ds.lang, tokens[:], spans)
            )
            tokens.clear()
            tags.clear()

    for line in Path(path).read_text(encoding="utf-8").splitlines():
        cols = line.split()
        if not cols:
            flush()
        else:
            tokens.append(cols[0])
            tags.append(cols[-1])
    flush()
    return examples


def _load_char_spans(path, source_id, split, ds, mapper, stats):
    f = ds.fields
    examples = []
    for n, row in enumerate(_read_jsonl(path)):
        tokens, offsets = tokenize(row[f.text])
        spans = []
        for ent in row.get(f.ents) or []:
            tok = char_span_to_tokens(offsets, ent[f.start], ent[f.end])
            if tok is None:
                stats["dropped_misaligned"] += 1
            else:
                spans.append((*tok, ent[f.label]))
        ex_id = str(row.get("id", f"{source_id}-{split}-{n}"))
        examples.append(Example(ex_id, source_id, ds.lang, tokens, mapper.map(spans)))
    return examples


def _load_social_raw(path, source_id, split, ds, mapper, stats):
    examples = []
    for row in _read_jsonl(path):
        tokens, _ = tokenize(pseudonymise(row["text"]))
        examples.append(Example(str(row["id"]), source_id, row.get("lang", ds.lang), tokens, []))
    return examples


def _load_unified(path, source_id, split, ds, mapper, stats):
    examples = []
    for row in _read_jsonl(path):
        ex = Example.from_json(row)
        validate(ex, ONTONOTES)
        ex.spans = mapper.map(ex.spans)
        examples.append(ex)
    return examples


_LOADERS = {
    "conll": _load_conll,
    "char_spans": _load_char_spans,
    "social_raw": _load_social_raw,
    "unified": _load_unified,
}


def load_split(ds: DictConfig, split: str, source_id: str) -> tuple[list[Example], dict]:
    """Load one split of a source. Labels are mapped to OntoNotes; unmapped ones are counted."""
    if ds.format not in _LOADERS:
        raise ValueError(f"{source_id}: unknown format {ds.format!r}")
    mapper = _Mapper(ds.get("label_map"))
    stats = {"dropped_misaligned": 0}
    examples = _LOADERS[ds.format](ds.paths[split], source_id, split, ds, mapper, stats)
    stats.update(
        n_examples=len(examples),
        n_spans=sum(len(e.spans) for e in examples),
        dropped_unmapped=dict(mapper.dropped),
    )
    return examples, stats
