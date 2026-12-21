"""nerproj-train: run a schedule of stages, evaluating and logging a model after each."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from omegaconf import DictConfig

from nerproj.config import hydra_main
from nerproj.data.paths import dataset_file, levels_file
from nerproj.data.schema import read_jsonl
from nerproj.eval.metrics import flatten_scores
from nerproj.eval.run import drop_gold_ids, evaluate_suites
from nerproj.tracking.wandb_io import declare_input, init_run, log_model, resolve_model_ref
from nerproj.train.backend import GlinerTrainBackend, TrainBackend
from nerproj.train.schedule import parse_schedule, sample_stage

log = logging.getLogger(__name__)
MODEL_ARTIFACT = "nerproj-model-{schedule}"


def _alias(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", text).strip("-")


def _cut_level(cfg: DictConfig, name: str, examples: list) -> list:
    """Keep only the posts of the nested sample level `social.level` (from levels.json)."""
    level = cfg.social.level
    path = levels_file(cfg)
    if not path.exists():
        raise FileNotFoundError(
            f"social.level={level} needs {path} (levels.json); run nerproj-sample first"
        )
    levels = json.loads(path.read_text())
    if name not in levels or level not in levels[name]:
        raise ValueError(f"{name}: level {level!r} not found in {path} (levels.json)")
    keep = set(levels[name][level])
    kept = [ex for ex in examples if ex.id in keep]
    log.info("%s: social.level=%s keeps %d of %d examples", name, level, len(kept), len(examples))
    return kept


def run_schedule(cfg: DictConfig, backend: TrainBackend) -> list[Path]:
    """Train each stage from the previous stage's output; return the saved model dirs."""
    init_from, stages = parse_schedule(cfg)
    run = init_run(cfg, "train")
    saved: list[Path] = []
    try:
        init = resolve_model_ref(init_from, run, cfg.model.name)
        if not stages:  # zero-shot baseline
            results = evaluate_suites(backend.predictor(init), cfg, run)
            flat = flatten_scores(results, prefix="eval")
            run.log({"stage_index": 0, **flat})
            run.summary.update(flat)
            return saved

        pools = {}
        for name in sorted({ds for st in stages for ds in st.mixture}):
            path = dataset_file(cfg, name, "train")
            social = cfg.datasets[name].format == "social_raw"
            if social and cfg.tagger.backend == "fake" and not cfg.tagger.get("allow_fake", False):
                raise ValueError(
                    f"{name}: refusing to train on data tagged by the 'fake' tagger "
                    f"({path}); pass the tagger you tagged with, e.g. tagger=openai_compat"
                )
            if not path.exists():
                hint = (
                    "run nerproj-tag with the same tagger=/labels="
                    if social
                    else ("run nerproj-prepare with the same labels=")
                )
                raise FileNotFoundError(f"{name}: training data {path} not found; {hint}")
            pools[name] = drop_gold_ids(cfg, read_jsonl(path), f"training pool {name}")
            if social and cfg.social.get("level"):
                pools[name] = _cut_level(cfg, name, pools[name])
            declare_input(run, f"{name}-tagged" if social else name, {"train": path})

        select = f"eval/{cfg.eval.select_metric}"
        best = float("-inf")
        for i, stage in enumerate(stages, start=1):
            examples, counts = sample_stage(stage, pools, cfg.seed)
            log.info("stage %s: %d examples %s, init=%s", stage.name, len(examples), counts, init)
            out_dir = Path(cfg.paths.output_dir) / "models" / run.id / _alias(stage.name)
            model_dir = backend.train_stage(init, examples, stage, out_dir, cfg.seed)

            results = evaluate_suites(backend.predictor(str(model_dir)), cfg, run)
            flat = flatten_scores(results, prefix="eval")
            run.log({"stage_index": i, **{f"stage/{k}": v for k, v in counts.items()}, **flat})
            run.summary.update({f"{stage.name}/{k}": v for k, v in flat.items()})

            # stage-<name> moves to the newest run of this schedule; run-<id>-* never move.
            aliases = [f"stage-{_alias(stage.name)}", f"run-{run.id}-{_alias(stage.name)}"]
            if flat.get(select, float("-inf")) > best:
                best = flat[select]
                aliases.append(f"run-{run.id}-best")
            meta = {"stage": stage.name, "stage_index": i, "init_from": init, "counts": counts,
                    "steps": stage.steps, "batch_size": stage.batch_size, "lr": stage.lr,
                    "label_set": cfg.labels.name, "metrics": flat}  # fmt: skip
            meta["select_metric"] = cfg.eval.select_metric
            log_model(run, MODEL_ARTIFACT.format(schedule=_alias(cfg.schedule.name)), model_dir,
                      aliases, meta)  # fmt: skip
            saved.append(model_dir)
            init = str(model_dir)
    finally:
        run.finish()
    return saved


@hydra_main
def main(cfg: DictConfig) -> None:
    run_schedule(cfg, GlinerTrainBackend(cfg))
