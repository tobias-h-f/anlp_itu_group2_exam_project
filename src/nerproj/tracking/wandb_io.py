"""Thin W&B layer: runs with a full run record, dataset/model artifacts, input lineage.

Licensed or personal data is logged as *reference* artifacts (checksum + path only), so
lineage is tracked without the text leaving approved storage. Works in offline mode.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import wandb
from omegaconf import DictConfig, OmegaConf

from nerproj.tracking.record import RunRecord, collect_run_record


def run_name(cfg: DictConfig, step: str, record: RunRecord) -> str:
    return f"{step}-{cfg.schedule.name}-{record.git_commit[:7]}-{record.user}"


def run_tags(cfg: DictConfig, step: str, record: RunRecord) -> list[str]:
    tags = [step, cfg.labels.name, cfg.schedule.name]
    return [*tags, "dirty"] if record.git_dirty else tags


def init_run(cfg: DictConfig, step: str):
    record = collect_run_record()
    config = OmegaConf.to_container(cfg, resolve=True)
    config["run_record"] = record.to_dict()
    Path(cfg.tracking.dir).mkdir(parents=True, exist_ok=True)
    return wandb.init(
        dir=cfg.tracking.dir,
        project=cfg.tracking.project,
        entity=cfg.tracking.entity,
        mode=cfg.tracking.mode,
        job_type=step,
        name=run_name(cfg, step, record),
        tags=run_tags(cfg, step, record),
        config=config,
    )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_dataset_artifact(
    name: str, files: dict[str, Path], metadata: dict, upload: bool
) -> wandb.Artifact:
    art = wandb.Artifact(name=name, type="dataset", metadata=metadata)
    for split, path in files.items():
        path = Path(path).resolve()
        entry = f"{split}{path.suffix}"
        if upload:
            art.add_file(str(path), name=entry)
        else:
            art.add_reference(f"file://{path}", name=entry, checksum=True)
    return art


def log_dataset(run, name: str, files: dict[str, Path], metadata: dict, upload: bool) -> None:
    run.log_artifact(build_dataset_artifact(name, files, metadata, upload))


def declare_input(run, name: str, files: dict[str, Path]) -> None:
    """Record files as inputs of `run`.

    Always writes path + sha256 into the run config. Online, also links the artifact as an
    input (identical content resolves to the same version). W&B forbids `use_artifact`
    offline, so offline runs rely on the checksums for lineage.
    """
    if _is_online(run):
        # One input artifact per split, so partial declarations never create partial versions
        # of the full dataset artifacts logged by prepare/tag.
        for split, path in files.items():
            run.use_artifact(build_dataset_artifact(f"{name}-{split}", {split: path}, {}, False))
    shas = {split: {"path": str(p), "sha256": _sha256(p)} for split, p in files.items()}
    inputs = {k: dict(v) for k, v in run.config.get("inputs", {}).items()}
    inputs.setdefault(name, {}).update(shas)
    run.config.update({"inputs": inputs}, allow_val_change=True)


def log_model(run, name: str, model_dir: Path, aliases: list[str], metadata: dict) -> None:
    art = wandb.Artifact(name=name, type="model", metadata=metadata)
    art.add_dir(str(model_dir))
    run.log_artifact(art, aliases=aliases)


def _is_online(run) -> bool:
    return run is not None and run.settings.mode not in ("offline", "disabled")


def resolve_model_ref(ref: str, run, base_name: str) -> str:
    """`base` -> base model id; local dir -> itself; `artifact:<name>:<alias>` -> downloaded dir."""
    if ref == "base":
        return base_name
    if ref.startswith("artifact:"):
        _, name, alias = ref.split(":", 2)
        if not _is_online(run):
            raise ValueError(
                f"{ref}: artifacts can only be downloaded online; pass a local path instead"
            )
        return run.use_artifact(f"{name}:{alias}", type="model").download()
    if Path(ref).exists():
        return str(ref)
    raise ValueError(
        f"model reference {ref!r} is not 'base', a local path or artifact:<name>:<alias>"
    )
