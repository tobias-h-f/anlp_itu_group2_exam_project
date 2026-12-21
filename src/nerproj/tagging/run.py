"""nerproj-tag: LLM-label pseudonymised social posts. Cached per post, safe to interrupt."""

from __future__ import annotations

import json
import logging
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from omegaconf import DictConfig
from tqdm import tqdm

from nerproj.config import CONFIG_DIR, hydra_main, load_label_set
from nerproj.data.conventions import normalise
from nerproj.data.paths import SOCIAL_TAGGED_SPLITS, processed_file, tagged_file
from nerproj.data.prepare import load_gold_ids
from nerproj.data.schema import Example, read_jsonl, write_jsonl
from nerproj.eval.metrics import Scores, flatten_scores, score_by_lang
from nerproj.tagging.align import align_entities
from nerproj.tagging.backends import Tagger, make_tagger
from nerproj.tagging.gate import run_gate
from nerproj.tagging.prompt import parse_response, prompt_hash, render_prompt
from nerproj.tracking.wandb_io import declare_input, init_run, log_dataset

log = logging.getLogger(__name__)


class ResponseCache:
    """Append-only JSONL of raw LLM answers keyed by post id (one file per tagger+prompt)."""

    def __init__(self, path: Path):
        self.path = path
        self.data: dict[str, str] = {}
        self.bad_lines = 0
        if path.exists():
            text = path.read_text(encoding="utf-8")
            for line in text.splitlines():
                if not line.strip():
                    continue
                try:  # a job killed mid-write leaves a truncated last line
                    row = json.loads(line)
                    self.data[row["id"]] = row["raw"]
                except (json.JSONDecodeError, KeyError, TypeError):
                    self.bad_lines += 1
            if self.bad_lines:
                log.warning("cache %s: skipped %d unreadable lines", path, self.bad_lines)
            if text and not text.endswith("\n"):
                with path.open("a", encoding="utf-8") as f:
                    f.write("\n")
        path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, post_id: str, raw: str) -> None:
        self.data[post_id] = raw
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"id": post_id, "raw": raw}, ensure_ascii=False) + "\n")


def load_template(path: str) -> str:
    """Prompt paths are relative to the repository root unless absolute."""
    p = Path(path)
    if not p.is_absolute():
        p = Path(CONFIG_DIR).parent / p
    return p.read_text(encoding="utf-8")


def _tag_split(examples, tagger, cache, template, labels, workers, desc="tagging",
               retry_malformed=False, conventions=False):  # fmt: skip
    """Tag the uncached posts. With retry_malformed, also re-ask posts whose cached answer
    does not parse (the new answer is appended to the cache and wins on reload). With
    conventions, the aligned spans are brought in line with OntoNotes (counted per rule)."""
    todo = [ex for ex in examples if ex.id not in cache.data
            or (retry_malformed and parse_response(cache.data[ex.id]) is None)]  # fmt: skip
    log.info("%s: %d posts, %d cached, %d to tag", desc, len(examples),
             len(examples) - len(todo), len(todo))  # fmt: skip

    def call(ex: Example):
        try:
            return (
                ex.id,
                tagger.complete(render_prompt(template, " ".join(ex.tokens), labels)),
                None,
            )
        except Exception as err:  # noqa: BLE001 - any backend failure is retried next run
            return ex.id, None, err

    errors = 0
    with (
        ThreadPoolExecutor(max_workers=max(1, workers)) as pool,
        tqdm(total=len(todo), desc=desc, unit="post", mininterval=5, disable=not todo) as bar,
    ):
        for post_id, raw, err in pool.map(call, todo):
            if err is not None:
                errors += 1
                bar.set_postfix(errors=errors, refresh=False)
                log.warning("tagging %s failed: %s", post_id, err)
            else:
                cache.add(post_id, raw)
            bar.update()

    stats = {"n_examples": 0, "n_spans": 0, "malformed": 0, "errors": errors,
             "not_found": 0, "unknown_label": 0, "overlap_dropped": 0, "compound": 0,
             "genitive": 0}  # fmt: skip
    rules: Counter = Counter()
    out = []
    for ex in examples:
        if ex.id not in cache.data:
            continue  # failed this run; retried next run
        ents = parse_response(cache.data[ex.id])
        if ents is None:
            # Excluded, not written as "no entities": that would teach the model false negatives.
            stats["malformed"] += 1
            continue
        spans, align_stats = align_entities(ex.tokens, ents, set(labels.labels))
        for k, v in align_stats.items():
            stats[k] += v
        new = Example(ex.id, ex.source, ex.lang, ex.tokens, spans)
        if conventions:
            new, fired = normalise(new, set(labels.labels))
            rules.update(fired)
        out.append(new)
        stats["n_spans"] += len(new.spans)
    stats["n_examples"] = len(out)
    if conventions:
        stats["conventions"] = dict(sorted(rules.items()))
    return out, stats


def _retry(cfg: DictConfig) -> bool:
    return bool(cfg.tagger.get("retry_malformed", False))


def _conventions(cfg: DictConfig) -> bool:
    return bool(cfg.get("conventions", False))


def _open_cache(cfg: DictConfig, p_hash: str) -> ResponseCache:
    """One cache per tagger + model + rendered-prompt inputs (template AND label set)."""
    labels = load_label_set(cfg.labels)
    key = prompt_hash(p_hash + json.dumps(labels.labels, sort_keys=True))
    name = f"{cfg.tagger.name}-{cfg.tagger.model}-{labels.name}-{key}".replace("/", "_")
    return ResponseCache(Path(cfg.paths.data_dir) / "cache" / "tagger" / f"{name}.jsonl")


def run_quality_check(cfg: DictConfig, tagger: Tagger) -> dict[str, dict[str, Scores]]:
    """Tag a fixed sample of gold dev data and score the LLM labels against the gold labels."""
    template = load_template(cfg.tagger.prompt)
    labels = load_label_set(cfg.labels)
    cache = _open_cache(cfg, prompt_hash(template))
    results = {}
    for source_id in cfg.tagger.quality_sources:
        path = processed_file(cfg, source_id, "dev")
        if not path.exists():
            log.warning("quality check: %s missing, skipped", path)
            continue
        gold = read_jsonl(path)
        random.Random(cfg.seed).shuffle(gold)
        gold = gold[: cfg.tagger.quality_n]
        tagged, _ = _tag_split(gold, tagger, cache, template, labels, cfg.tagger.max_concurrency,
                               desc=f"quality {source_id}",
                               retry_malformed=_retry(cfg),
                               conventions=_conventions(cfg))  # fmt: skip
        by_id = {ex.id: ex.spans for ex in tagged}
        scored = [ex for ex in gold if ex.id in by_id]
        results[source_id] = score_by_lang(scored, [by_id[ex.id] for ex in scored])
    return results


def _tag_gold(cfg, run, tagger, cache, template, labels, p_hash) -> dict:
    """LLM labels for the hand-labelled posts, for the LLM-vs-human agreement check only.

    Written next to the other tagged data but under social_gold/, which is eval-only and never
    read by training. Compare with nerproj-evaluate eval.mode=compare
    eval.reference=<processed social_gold file> eval.candidate=<this file>.
    """
    src = processed_file(cfg, "social_gold", "test")
    posts = [Example(e.id, e.source, e.lang, e.tokens, []) for e in read_jsonl(src)]
    tagged, stats = _tag_split(posts, tagger, cache, template, labels, cfg.tagger.max_concurrency,
                               desc="social_gold",
                               retry_malformed=_retry(cfg),
                               conventions=_conventions(cfg))  # fmt: skip
    dst = tagged_file(cfg, "social_gold", "test")
    write_jsonl(dst, tagged)
    declare_input(run, "social_gold", {"test": src})
    meta = {"model": cfg.tagger.model, "prompt_hash": p_hash, "label_set": labels.name,
            "stats": stats}  # fmt: skip
    log_dataset(run, "social_gold-llm", {"test": dst}, meta, upload=False)
    log.info("tagged hand-labelled posts for comparison: %s -> %s", stats, dst)
    return {"test": stats}


def run_tag(cfg: DictConfig, tagger: Tagger | None = None) -> dict[str, dict]:
    tagger = tagger or make_tagger(cfg)
    template = load_template(cfg.tagger.prompt)
    p_hash = prompt_hash(template)
    labels = load_label_set(cfg.labels)
    gold_ids = load_gold_ids(cfg)
    cache = _open_cache(cfg, p_hash)

    run = init_run(cfg, "tag")
    all_stats: dict[str, dict] = {}
    try:
        gate_cfg = cfg.tagger.get("gate")
        if cfg.tagger.target == "social" and gate_cfg is not None and gate_cfg.enabled:
            result = run_gate(cfg, tagger, cache, template, labels, run)
            min_f1 = gate_cfg.min_f1
            all_stats["gate"] = {
                k: {m: getattr(v, m) for m in ("micro_p", "micro_r", "micro_f1", "macro_f1")}
                for k, v in result.items()
            }
            all_stats["gate"]["passed"] = result["all"].micro_f1 * 100 >= min_f1
            all_stats["gate"]["forced"] = bool(gate_cfg.force)
        if cfg.tagger.target == "social_gold":
            all_stats["social_gold"] = _tag_gold(cfg, run, tagger, cache, template, labels, p_hash)
            return all_stats
        for source_id in cfg.tagger.sources:
            all_stats[source_id] = {}
            inputs, outputs = {}, {}
            for split in SOCIAL_TAGGED_SPLITS:
                src = processed_file(cfg, source_id, split)
                examples = [ex for ex in read_jsonl(src) if ex.id not in gold_ids]
                tagged, stats = _tag_split(examples, tagger, cache, template, labels,
                                           cfg.tagger.max_concurrency,
                                           desc=f"{source_id}/{split}",
                                           retry_malformed=_retry(cfg),
                                           conventions=_conventions(cfg))  # fmt: skip
                dst = tagged_file(cfg, source_id, split)
                write_jsonl(dst, tagged)
                all_stats[source_id][split] = stats
                inputs[split], outputs[split] = src, dst
                log.info("tagged %s/%s: %s", source_id, split, stats)
            declare_input(run, source_id, inputs)
            meta = {
                "backend": cfg.tagger.backend, "model": cfg.tagger.model,
                "tagger_name": cfg.tagger.name, "prompt": cfg.tagger.prompt,
                "prompt_hash": p_hash, "label_set": labels.name,
                "temperature": cfg.tagger.temperature,
                "date": datetime.now(UTC).isoformat(timespec="seconds"),
                "stats": all_stats[source_id],
            }  # fmt: skip
            log_dataset(run, f"{source_id}-tagged", outputs, meta, upload=False)
        run.summary["tagging"] = all_stats
        if cfg.tagger.quality_check:
            quality = run_quality_check(cfg, tagger)
            flat = flatten_scores(quality, prefix="tagger_quality")
            run.log(flat)
            run.summary.update(flat)
            for key, value in sorted(flat.items()):
                log.info("quality %s = %.4f", key, value)
    finally:
        run.finish()
    return all_stats


@hydra_main
def main(cfg: DictConfig) -> None:
    run_tag(cfg)
