"""nerproj-sample: draw sized, disjoint social samples from Hugging Face datasets.

Streams Reddit/Bluesky posts, filters and dedupes them, splits them into a hand-label pool and a
tagging pool, selects word-targeted samples and writes the raw files read by nerproj-prepare.
Output is byte-deterministic so a re-run after an interrupted session changes nothing.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Iterable, Iterator
from itertools import islice
from pathlib import Path

from omegaconf import DictConfig

from nerproj.config import hydra_main
from nerproj.data.paths import annotated_dir, levels_file, sample_stats_file, to_label_file
from nerproj.data.sample import (
    Post,
    allocate_gold,
    check_disjoint,
    clean_post,
    dedupe,
    levels,
    make_id,
    normalise,
    pool_of,
    rank_sort,
    select_language,
)
from nerproj.tracking.wandb_io import init_run, log_dataset

log = logging.getLogger(__name__)


def iter_hf_rows(src: DictConfig) -> Iterator[dict]:
    from datasets import load_dataset

    ds = load_dataset(src.hf, src.config, split="train", streaming=True, revision=src.revision)
    if src.get("scan_rows"):
        ds = islice(ds, int(src.scan_rows))
    for row in ds:
        yield {
            "text": row[src.text_field],
            "id": row.get(src.id_field) if src.id_field else None,
        }


def make_lingua_detector() -> Callable[[str, str], float]:
    from lingua import Language, LanguageDetectorBuilder

    detector = LanguageDetectorBuilder.from_languages(
        Language.DANISH,
        Language.BOKMAL,
        Language.NYNORSK,
        Language.SWEDISH,
        Language.ENGLISH,
        Language.GERMAN,
    ).build()
    langs = {"da": Language.DANISH, "en": Language.ENGLISH}

    def detect(text: str, lang: str) -> float:
        return detector.compute_language_confidence(text, langs[lang])

    return detect


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _guard_relabel(cfg: DictConfig, path: Path, rows: list[dict]) -> None:
    """Refuse to replace a to-label file once annotators have started on it."""
    if cfg.sample.get("allow_relabel") or not path.exists():
        return
    adir = annotated_dir(cfg)
    if not (adir.is_dir() and any(adir.glob("*.jsonl"))):
        return
    new = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    if new != path.read_text(encoding="utf-8"):
        raise ValueError(
            f"{path} would change but annotation has started ({adir} has files). Re-sampling "
            "would replace the hand-label set; set sample.allow_relabel=true to override"
        )


def _check_texts_disjoint(tagged: list[Post], gold: list[Post]) -> None:
    gold_by_norm = {p.norm: p.id for p in gold}
    bad = sorted({(p.id, gold_by_norm[p.norm]) for p in tagged if p.norm in gold_by_norm})
    if bad:
        raise ValueError(f"same text both tagged and hand-labelled (tagged id, gold id): {bad}")


def run_sample(
    cfg: DictConfig,
    rows: Callable[[str, DictConfig], Iterable[dict]] | None = None,
    detect: Callable[[str, str], float] | None = None,
) -> dict:
    sc = cfg.sample
    rows = rows or (lambda name, src: iter_hf_rows(src))
    detect = detect or make_lingua_detector()

    # 1. stream + clean, in config order (dedupe keeps the first occurrence)
    posts: list[Post] = []
    seen_raw: dict[tuple[str, str], str] = {}
    src_stats: dict[str, dict] = {}
    for name, src in sc.sources.items():
        scanned, dropped, n_ok = 0, {}, 0
        for row in rows(name, src):
            scanned += 1
            text = str(row["text"] or "")
            tokens, reason = clean_post(
                text, src.lang, detect, sc.min_tokens, sc.max_tokens, sc.min_lang_conf
            )
            if tokens is None:
                dropped[reason] = dropped.get(reason, 0) + 1
                continue
            norm = normalise(text)
            raw_id = row.get("id")
            if raw_id:
                if seen_raw.setdefault((name, str(raw_id)), norm) != norm:
                    raise ValueError(f"{name}: raw id {raw_id!r} occurs twice with different text")
            posts.append(
                Post(
                    make_id(name, str(raw_id) if raw_id else None, norm),
                    name,
                    src.lang,
                    src.platform,
                    text,
                    tokens,
                    len(text.split()),
                    norm,
                )
            )
            n_ok += 1
        src_stats[name] = {
            "scanned": scanned,
            "dropped": dict(sorted(dropped.items())),
            "n_ok": n_ok,
        }
        log.info("%s: scanned %d, kept %d", name, scanned, n_ok)

    # 2. dedupe across all sources, then split into pools
    posts, _ = dedupe(posts)
    pools: dict[str, dict[str, list[Post]]] = {n: {"tag": [], "gold": []} for n in sc.sources}
    for p in posts:
        pools[p.source][pool_of(p.id, sc.seed, sc.gold_pool_fraction)].append(p)

    # 3. per language: select tagging sample and hand-label sample
    tagged: dict[str, list[Post]] = {}
    gold_out: dict[str, list[tuple[Post, bool]]] = {}
    gold_stats: dict[str, dict] = {}
    for lang in dict.fromkeys(s.lang for s in sc.sources.values()):
        names = [n for n, s in sc.sources.items() if s.lang == lang]
        target = math.ceil(
            sc.train_words_4x[lang] * 0.5 / (1 - cfg.social.silver_eval_fraction) * (1 + sc.buffer)
        )
        tag_ranked = {n: rank_sort(pools[n]["tag"], sc.seed) for n in names}
        selected, sel_stats = select_language(tag_ranked, target)
        for n in names:
            tagged[n] = selected[n]
            src_stats[n].update(sel_stats[n])
        gold_ranked = {n: rank_sort(pools[n]["gold"], sc.seed) for n in names}
        gposts, double, gstats = allocate_gold(
            gold_ranked, sc.gold_posts[lang], sc.gold_double[lang], sc.seed
        )
        gold_out[lang] = [(p, p.id in double) for p in gposts]
        gold_stats[lang] = gstats

    all_tagged = [p for ps in tagged.values() for p in ps]
    all_gold = [p for ps in gold_out.values() for p, _ in ps]
    check_disjoint(all_tagged, all_gold)
    _check_texts_disjoint(all_tagged, all_gold)

    # 4. write files
    files: dict[str, Path] = {}
    for name, ps in tagged.items():
        path = Path(cfg.datasets[name].paths.all)
        out = [
            {"id": p.id, "text": p.text, "lang": p.lang, "platform": p.platform, "rank": i}
            for i, p in enumerate(ps)
        ]
        _write_jsonl(path, out)
        files[name] = path
    lv = {name: levels(ps) for name, ps in tagged.items()}
    lv_path = levels_file(cfg)
    lv_path.parent.mkdir(parents=True, exist_ok=True)
    lv_path.write_text(json.dumps(lv, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    files["levels"] = lv_path
    for lang, items in gold_out.items():
        path = to_label_file(cfg, lang)
        rows_out = [
            {
                "id": p.id,
                "source": p.source,
                "lang": p.lang,
                "platform": p.platform,
                "double": dbl,
                "annotator": None,
                "tokenized_text": p.tokens,
                "ner": [],
            }
            for p, dbl in items
        ]
        _guard_relabel(cfg, path, rows_out)
        _write_jsonl(path, rows_out)
        files[f"to_label_{lang}"] = path

    # 5. stats
    for name, ps in tagged.items():
        st = src_stats[name]
        st["duplicates"] = st["n_ok"] - sum(len(v) for v in pools[name].values())
        st["pool_posts"] = {k: len(v) for k, v in pools[name].items()}
        st["selected_posts"] = len(ps)
        st["selected_words"] = sum(p.words for p in ps)
        st["mean_words"] = round(st["selected_words"] / len(ps), 2) if ps else 0.0
    stats = {"sources": src_stats, "gold": gold_stats}
    stats_path = sample_stats_file(cfg)
    stats_path.write_text(json.dumps(stats, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    files["sample_stats"] = stats_path

    run = init_run(cfg, "sample")
    try:
        run.log(
            {
                f"{n}/{k}": v
                for n, st in src_stats.items()
                for k, v in st.items()
                if isinstance(v, int | float)
            }
        )
        log_dataset(run, "social-sample", files, stats, upload=False)
    finally:
        run.finish()
    return stats


@hydra_main
def main(cfg: DictConfig) -> None:
    run_sample(cfg)
