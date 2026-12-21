"""nerproj-label-stats: descriptive label statistics per domain and language.

Domains: `standard` (DANSK, OntoNotes), `social_llm` (LLM-tagged Reddit/Bluesky) and
`social_human` (hand-labelled social_gold, split by each post's language). Reads whatever
files exist and skips the rest. Writes counts only (no text) to
`<output_dir>/label_stats/<label set>/label_stats.{json,csv,md}`.

The tagged files depend on the tagger, so pass the one that produced them, e.g.
`nerproj-label-stats tagger=gemma4`.
"""

from __future__ import annotations

import csv
import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from omegaconf import DictConfig

from nerproj.config import hydra_main, load_label_set
from nerproj.data.paths import SOCIAL_TAGGED_SPLITS, dataset_file, label_stats_dir
from nerproj.data.schema import Example, read_jsonl

log = logging.getLogger(__name__)

DOMAINS = ("standard", "social_llm", "social_human")
LANGS = ("da", "en")


@dataclass
class Tally:
    n_examples: int = 0
    n_tokens: int = 0
    n_spans: int = 0
    n_empty: int = 0
    span_tokens: int = 0
    labels: Counter = field(default_factory=Counter)

    def add(self, ex: Example) -> None:
        self.n_examples += 1
        self.n_tokens += len(ex.tokens)
        self.n_spans += len(ex.spans)
        self.n_empty += not ex.spans
        for s, e, label in ex.spans:
            self.span_tokens += e - s + 1
            self.labels[label] += 1

    def merge(self, other: Tally) -> None:
        for name in ("n_examples", "n_tokens", "n_spans", "n_empty", "span_tokens"):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        self.labels.update(other.labels)

    def summary(self, order: list[str]) -> dict:
        n = self.n_spans
        labels = sorted(
            self.labels, key=lambda lab: (order.index(lab) if lab in order else 99, lab)
        )
        return {
            "n_examples": self.n_examples,
            "n_tokens": self.n_tokens,
            "n_spans": n,
            "spans_per_example": n / self.n_examples if self.n_examples else 0.0,
            "spans_per_100_tokens": 100 * n / self.n_tokens if self.n_tokens else 0.0,
            "empty_share": self.n_empty / self.n_examples if self.n_examples else 0.0,
            "mean_span_tokens": self.span_tokens / n if n else 0.0,
            "label_counts": {lab: self.labels[lab] for lab in labels},
            "label_shares": {lab: self.labels[lab] / n for lab in labels},
        }


def _domain(source_id: str, ds: DictConfig) -> str:
    if ds.get("eval_only"):
        return "social_human"
    return "social_llm" if ds.social else "standard"


def _files(cfg: DictConfig):
    """Yield (source, domain, split, path) for every split a dataset can have."""
    for sid, ds in cfg.datasets.items():
        if ds.format == "social_raw":
            splits = SOCIAL_TAGGED_SPLITS
        else:
            splits = tuple(ds.paths)
        for split in splits:
            # unified files (social_gold) are already in our format: read them where they are
            path = (
                Path(ds.paths[split]) if ds.format == "unified" else dataset_file(cfg, sid, split)
            )
            yield sid, _domain(sid, ds), split, path


def run_label_stats(cfg: DictConfig) -> dict:
    order = list(load_label_set(cfg.labels).labels)
    rows: list[dict] = []
    groups: dict[tuple[str, str], Tally] = {}
    missing: list[str] = []
    for sid, domain, split, path in _files(cfg):
        if not path.exists():
            missing.append(f"{sid}/{split}")
            continue
        per_lang: dict[str, Tally] = {}
        for ex in read_jsonl(path):
            per_lang.setdefault(ex.lang, Tally()).add(ex)
        for lang, tally in sorted(per_lang.items()):
            rows.append({"domain": domain, "lang": lang, "source": sid, "split": split}
                        | tally.summary(order))  # fmt: skip
            groups.setdefault((domain, lang), Tally()).merge(tally)
    if missing:
        log.info("no file (skipped): %s", ", ".join(missing))

    group_rows = [
        {"domain": d, "lang": lang} | groups[(d, lang)].summary(order)
        for d in DOMAINS
        for lang in sorted({lg for dd, lg in groups if dd == d})
    ]
    result = {"label_set": cfg.labels.name, "groups": group_rows, "rows": rows, "missing": missing}
    _write(label_stats_dir(cfg), result, order)
    return result


def _write(out: Path, result: dict, order: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "label_stats.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    with (out / "label_stats.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["level", "domain", "lang", "source", "split", "label", "count", "share"])
        for level, items in (("group", result["groups"]), ("split", result["rows"])):
            for r in items:
                where = [level, r["domain"], r["lang"], r.get("source", ""), r.get("split", "")]
                for lab, count in r["label_counts"].items():
                    w.writerow([*where, lab, count, f"{r['label_shares'][lab]:.4f}"])

    (out / "label_stats.md").write_text(_markdown(result, order), encoding="utf-8")
    log.info("label stats written to %s", out)


def _markdown(result: dict, order: list[str]) -> str:
    groups = result["groups"]
    heads = [f"{g['domain']} {g['lang']}" for g in groups]
    lines = [
        f"# Label distribution ({result['label_set']})",
        "",
        "Share of spans per label (count in brackets), per domain and language.",
        "",
        "| Label | " + " | ".join(heads) + " |",
        "|---|" + "---:|" * len(heads),
    ]
    labels = order + sorted({lab for g in groups for lab in g["label_counts"]} - set(order))
    for lab in labels:
        cells = [
            f"{100 * g['label_shares'].get(lab, 0):.1f} % ({g['label_counts'].get(lab, 0)})"
            for g in groups
        ]
        lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    lines += ["", "| Measure | " + " | ".join(heads) + " |", "|---|" + "---:|" * len(heads)]
    for key, fmt in (
        ("n_examples", "{:d}"), ("n_tokens", "{:d}"), ("n_spans", "{:d}"),
        ("spans_per_example", "{:.2f}"), ("spans_per_100_tokens", "{:.2f}"),
        ("empty_share", "{:.1%}"), ("mean_span_tokens", "{:.2f}"),
    ):  # fmt: skip
        lines.append(f"| {key} | " + " | ".join(fmt.format(g[key]) for g in groups) + " |")
    if result["missing"]:
        lines += ["", "Not found (skipped): " + ", ".join(result["missing"])]
    return "\n".join(lines) + "\n"


@hydra_main
def main(cfg: DictConfig) -> None:
    run_label_stats(cfg)
