"""Strict span-level precision / recall / F1, per label and per language."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from nerproj.data.schema import Example, Span


@dataclass
class Scores:
    micro_p: float
    micro_r: float
    micro_f1: float
    macro_f1: float
    per_label: dict[str, dict[str, float | int]] = field(default_factory=dict)


def _prf(tp: int, n_pred: int, n_gold: int) -> tuple[float, float, float]:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def span_scores(gold: list[list[Span]], pred: list[list[Span]]) -> Scores:
    """Exact (start, end, label) match. Macro-F1 over labels seen in gold or predictions."""
    if len(gold) != len(pred):
        raise ValueError(f"{len(gold)} gold vs {len(pred)} predicted examples")
    tp, n_gold, n_pred = Counter(), Counter(), Counter()
    for g, p in zip(gold, pred, strict=True):
        g_set, p_set = set(g), set(p)
        for _, _, label in g_set:
            n_gold[label] += 1
        for span in p_set:
            n_pred[span[2]] += 1
            if span in g_set:
                tp[span[2]] += 1
    per_label = {}
    for label in sorted(set(n_gold) | set(n_pred)):
        p, r, f1 = _prf(tp[label], n_pred[label], n_gold[label])
        per_label[label] = {"p": p, "r": r, "f1": f1, "support": n_gold[label],
                            "n_pred": n_pred[label]}  # fmt: skip
    mp, mr, mf1 = _prf(sum(tp.values()), sum(n_pred.values()), sum(n_gold.values()))
    macro = sum(v["f1"] for v in per_label.values()) / len(per_label) if per_label else 0.0
    return Scores(mp, mr, mf1, macro, per_label)


def score_by_lang(examples: list[Example], preds: list[list[Span]]) -> dict[str, Scores]:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, ex in enumerate(examples):
        groups[ex.lang].append(i)
    out = {"all": span_scores([e.spans for e in examples], preds)}
    for lang, idx in sorted(groups.items()):
        out[lang] = span_scores([examples[i].spans for i in idx], [preds[i] for i in idx])
    return out


def flatten_scores(results: dict[str, dict[str, Scores]], prefix: str) -> dict[str, float]:
    flat = {}
    for suite, by_lang in results.items():
        for lang, s in by_lang.items():
            base = f"{prefix}/{suite}/{lang}"
            for name in ("micro_p", "micro_r", "micro_f1", "macro_f1"):
                flat[f"{base}/{name}"] = getattr(s, name)
    return flat
