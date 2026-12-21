"""nerproj-prepare: raw sources -> unified JSONL (+ stats, + W&B dataset artifacts)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from omegaconf import DictConfig

from nerproj.config import hydra_main, load_label_set
from nerproj.data.conventions import normalise_all
from nerproj.data.paths import processed_file
from nerproj.data.schema import Example, read_jsonl, write_jsonl
from nerproj.data.social import split_social
from nerproj.data.sources import ONTONOTES, load_split
from nerproj.tracking.wandb_io import init_run, log_dataset

log = logging.getLogger(__name__)


def load_gold_ids(cfg: DictConfig) -> set[str]:
    path = Path(cfg.social.gold_ids_path)
    if not path.exists():
        log.warning("no hand-labelled social file at %s; nothing excluded", path)
        return set()
    return {ex.id for ex in read_jsonl(path)}


def _source_splits(cfg: DictConfig, source_id: str, gold_ids: set[str]):
    """Yield (split, examples, stats) for one source, before label-set conversion."""
    ds = cfg.datasets[source_id]
    if ds.format == "social_raw":
        examples, stats = load_split(ds, "all", source_id)
        parts = split_social(examples, gold_ids, cfg.social.silver_eval_fraction, cfg.seed)
        for split, exs in parts.items():
            yield split, exs, {**stats, "n_examples": len(exs), "excluded_gold": len(examples)
                               - sum(len(p) for p in parts.values())}  # fmt: skip
    else:
        for split in ds.paths:
            yield split, *load_split(ds, split, source_id)


def prepare_source(cfg: DictConfig, source_id: str, gold_ids: set[str]) -> dict[str, dict]:
    labels = load_label_set(cfg.labels)
    ds = cfg.datasets[source_id]
    relabel = bool(cfg.get("conventions", False)) and bool(ds.get("conventions", False))
    stats: dict[str, dict] = {}
    for split, examples, split_stats in _source_splits(cfg, source_id, gold_ids):
        conventions: dict[str, int] = {}
        if relabel:  # on the OntoNotes labels, before the label-set conversion
            examples, conventions = normalise_all(examples, set(ONTONOTES))
        dropped_by_label_set = 0
        converted = []
        for ex in examples:
            spans, dropped = labels.convert(ex.spans)
            dropped_by_label_set += dropped
            converted.append(Example(ex.id, ex.source, ex.lang, ex.tokens, spans))
        write_jsonl(processed_file(cfg, source_id, split), converted)
        stats[split] = {
            **split_stats,
            "n_spans": sum(len(e.spans) for e in converted),
            "dropped_by_label_set": dropped_by_label_set,
            **({"conventions": conventions} if relabel else {}),
            "label_counts": _label_counts(converted),
        }
    out_dir = processed_file(cfg, source_id, "x").parent
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def _label_counts(examples: list[Example]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for ex in examples:
        for _, _, label in ex.spans:
            counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))


def run_prepare(cfg: DictConfig) -> dict[str, dict]:
    sources = list(cfg.prepare.sources or cfg.datasets.keys())
    gold_ids = load_gold_ids(cfg)
    run = init_run(cfg, "prepare")
    all_stats = {}
    try:
        for source_id in sources:
            ds = cfg.datasets[source_id]
            missing = [p for p in ds.paths.values() if not Path(p).exists()]
            if missing and ds.get("eval_only", False):
                log.warning("%s: %s not found yet, skipped", source_id, missing)
                continue
            stats = prepare_source(cfg, source_id, gold_ids)
            all_stats[source_id] = stats
            files = {split: processed_file(cfg, source_id, split) for split in stats}
            meta = {"label_set": cfg.labels.name, "stats": stats}
            log_dataset(run, source_id, files, meta, upload=bool(cfg.datasets[source_id].upload))
            log.info("prepared %s: %s", source_id, {s: v["n_examples"] for s, v in stats.items()})
    finally:
        run.finish()
    return all_stats


@hydra_main
def main(cfg: DictConfig) -> None:
    run_prepare(cfg)
