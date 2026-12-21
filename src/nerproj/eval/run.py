"""nerproj-evaluate: score a model on eval suites, or compare two annotation files."""

from __future__ import annotations

import logging
from pathlib import Path

import wandb
from omegaconf import DictConfig

from nerproj.config import hydra_main, load_label_set
from nerproj.data.paths import dataset_file
from nerproj.data.prepare import load_gold_ids
from nerproj.data.schema import Example, read_jsonl, validate
from nerproj.eval.metrics import Scores, flatten_scores, score_by_lang
from nerproj.eval.predict import GlinerPredictor, Predictor
from nerproj.tracking.wandb_io import declare_input, init_run, resolve_model_ref

log = logging.getLogger(__name__)


def drop_gold_ids(cfg: DictConfig, examples: list[Example], where: str) -> list[Example]:
    """Hand-labelled posts must never be trained on or double-counted in silver eval."""
    gold = load_gold_ids(cfg)
    kept = [ex for ex in examples if ex.id not in gold]
    if len(kept) != len(examples):
        log.warning("%s: dropped %d hand-labelled posts", where, len(examples) - len(kept))
    return kept


def evaluate_suites(predictor: Predictor, cfg: DictConfig, run=None) -> dict[str, dict]:
    """Score every configured suite whose file exists. Missing files are skipped with a warning."""
    results: dict[str, dict[str, Scores]] = {}
    for suite, spec in cfg.eval.suites.items():
        path = dataset_file(cfg, spec.dataset, spec.split)
        if not path.exists():
            log.warning("eval suite %s: %s not found, skipped", suite, path)
            continue
        examples = read_jsonl(path)
        if not cfg.datasets[spec.dataset].get("eval_only", False):
            examples = drop_gold_ids(cfg, examples, f"eval suite {suite}")
        preds = predictor.predict(examples)
        results[suite] = score_by_lang(examples, preds)
        if run is not None:
            declare_input(run, f"{spec.dataset}", {spec.split: path})
            _log_details(run, suite, examples, preds, results[suite], cfg.eval.max_error_samples)
    return results


def _log_details(run, suite, examples, preds, scores, max_errors) -> None:
    """Per-label table + error samples as (id, gold, pred) only — never raw text."""
    rows = [[lang, label, v["p"], v["r"], v["f1"], v["support"], v["n_pred"]]
            for lang, s in scores.items() for label, v in s.per_label.items()]  # fmt: skip
    run.log({f"eval/{suite}/per_label": wandb.Table(
        columns=["lang", "label", "p", "r", "f1", "support", "n_pred"], data=rows)})  # fmt: skip
    errors = [[ex.id, str(ex.spans), str(p)] for ex, p in zip(examples, preds, strict=True)
              if set(ex.spans) != set(p)][:max_errors]  # fmt: skip
    run.log({f"eval/{suite}/errors": wandb.Table(columns=["id", "gold", "pred"], data=errors)})


def compare(
    reference: Path, candidate: Path, labels: set[str] | None = None
) -> tuple[dict[str, Scores], int]:
    """Score `candidate` annotations against `reference` (e.g. LLM vs human), matched by id.

    Ids missing in the candidate, or tokenised differently, are excluded and counted. If
    `labels` is given, both files must use only those labels (same label set).
    """
    ref = read_jsonl(reference)
    cand = {ex.id: ex for ex in read_jsonl(candidate)}
    if labels is not None:
        for ex in [*ref, *cand.values()]:
            validate(ex, labels)
    present: list[Example] = [ex for ex in ref if ex.id in cand and cand[ex.id].tokens == ex.tokens]
    missing = len(ref) - len(present)
    if missing:
        log.warning("%d reference ids missing in candidate or tokenised differently", missing)
    return score_by_lang(present, [cand[ex.id].spans for ex in present]), missing


def run_evaluate(cfg: DictConfig, predictor: Predictor | None = None) -> dict[str, dict]:
    run = init_run(cfg, "evaluate")
    try:
        if cfg.eval.mode == "compare":
            ref, cand = Path(cfg.eval.reference), Path(cfg.eval.candidate)
            declare_input(run, "compare-reference", {"reference": ref})
            declare_input(run, "compare-candidate", {"candidate": cand})
            scores, missing = compare(ref, cand, set(load_label_set(cfg.labels).labels))
            results = {"compare": scores}
            run.summary["compare/missing_in_candidate"] = missing
        elif cfg.eval.mode == "suites":
            if predictor is None:
                model_path = resolve_model_ref(cfg.eval.model, run, cfg.model.name)
                predictor = GlinerPredictor(model_path, load_label_set(cfg.labels),
                                            cfg.model.threshold, cfg.eval.batch_size)  # fmt: skip
            results = evaluate_suites(predictor, cfg, run)
        else:
            raise ValueError(f"unknown eval.mode {cfg.eval.mode!r}")
        flat = flatten_scores(results, prefix="eval")
        run.log(flat)
        run.summary.update(flat)
        for key, value in flat.items():
            if key.endswith("/micro_f1"):
                log.info("%s = %.4f", key, value)
    finally:
        run.finish()
    return results


@hydra_main
def main(cfg: DictConfig) -> None:
    run_evaluate(cfg)
