"""DaN+ gate: score the tagging LLM on hand-annotated Danish social media before tagging posts."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from nerproj.config import CONFIG_DIR, LabelSet, load_label_set
from nerproj.data.schema import Example, Span
from nerproj.data.social import pseudonymise
from nerproj.data.sources import _bio_spans
from nerproj.data.tokenize import tokenize
from nerproj.eval.metrics import Scores, flatten_scores, span_scores

log = logging.getLogger(__name__)


class GateFailed(RuntimeError):
    """The LLM scored below the DaN+ threshold."""


def coarse_for_gate() -> LabelSet:
    """Coarse label set with NORP dropped (DaN+ does not annotate nationalities as MISC)."""
    node = OmegaConf.load(Path(CONFIG_DIR) / "labels" / "coarse.yaml")
    ls = load_label_set(node)
    return replace(ls, from_ontonotes={**ls.from_ontonotes, "NORP": None})


def read_danplus(path: Path, genre: str) -> list[Example]:
    """Layer-1 DaN+ TSV (token, layer1, layer2); -part/-deriv tags and placeholder spans dropped."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"DaN+ gate file missing: {path}")
    sentences, cur = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            if cur:
                sentences.append(cur)
            cur = []
            continue
        cols = line.split("\t")
        cur.append((cols[0], cols[1] if len(cols) > 1 else "O"))
    if cur:
        sentences.append(cur)

    out = []
    for n, sent in enumerate(sentences):
        tags = ["O" if t.endswith(("part", "deriv")) else t for _, t in sent]
        subs, placeholder, start_of = [], [], []
        for tok, _ in sent:
            ph = pseudonymise(tok)
            pieces = [ph] if ph != tok else tokenize(tok)[0]
            start_of.append(len(subs))
            subs.extend(pieces)
            placeholder.append(ph != tok)
        start_of.append(len(subs))
        spans: list[Span] = []
        for s, e, label in _bio_spans(tags):
            if any(placeholder[s : e + 1]):
                continue
            spans.append((start_of[s], start_of[e + 1] - 1, label))
        out.append(Example(f"danplus-{genre}-{n}", f"danplus_{genre}", "da", subs, spans))
    return out


def _score(examples, tagger_spans) -> Scores:
    return span_scores([e.spans for e in examples], [tagger_spans.get(e.id, []) for e in examples])


def run_gate(cfg: DictConfig, tagger, cache, template, labels, run) -> dict[str, Scores]:
    from nerproj.tagging.run import _retry, _tag_split

    if labels.name != "ontonotes18":
        raise ValueError(f"DaN+ gate requires labels=ontonotes18 (got {labels.name!r})")
    gate = cfg.tagger.gate
    genres = {g: read_danplus(Path(p), g) for g, p in gate.files.items()}
    coarse = coarse_for_gate()
    result: dict[str, Scores] = {}
    malformed = 0
    preds: dict[str, list[Span]] = {}
    for genre, examples in genres.items():
        tagged, stats = _tag_split(examples, tagger, cache, template, labels,
                                   cfg.tagger.max_concurrency,
                                   desc=f"DaN+ gate {genre}",
                                   retry_malformed=_retry(cfg))  # fmt: skip
        if stats["errors"] > 0:
            raise RuntimeError(
                f"DaN+ gate: {stats['errors']} backend errors; rerun (answers are cached, "
                "only the failed sentences are retried) instead of scoring a partial run"
            )
        # malformed answers are absent from `tagged`: scored as an empty prediction
        malformed += stats["malformed"]
        for ex in tagged:
            preds[ex.id] = coarse.convert(ex.spans)[0]
    everything = [ex for exs in genres.values() for ex in exs]
    result["all"] = _score(everything, preds)
    for genre, examples in genres.items():
        result[genre] = _score(examples, preds)

    min_f1 = gate.min_f1
    passed = result["all"].micro_f1 * 100 >= min_f1
    flat = flatten_scores({"danplus": result}, "tagger_gate")
    flat.update({"tagger_gate/passed": float(passed), "tagger_gate/forced": float(bool(gate.force)),
                 "tagger_gate/malformed": malformed})  # fmt: skip
    run.log(flat)
    run.summary.update(flat)
    log.info("DaN+ gate micro-F1 %.1f (min %s, malformed %d)", result["all"].micro_f1 * 100,
             min_f1, malformed)  # fmt: skip
    if not passed and not gate.force:
        raise GateFailed(f"DaN+ gate: micro-F1 {result['all'].micro_f1 * 100:.1f} below {min_f1}")
    return result
