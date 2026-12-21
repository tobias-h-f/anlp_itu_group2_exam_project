"""Where each dataset split lives after prepare / tagging."""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig

SOCIAL_TAGGED_SPLITS = ("train", "silver_eval")


def processed_file(cfg: DictConfig, source_id: str, split: str) -> Path:
    return Path(cfg.paths.processed_dir) / source_id / f"{split}.jsonl"


def tagged_file(cfg: DictConfig, source_id: str, split: str) -> Path:
    return Path(cfg.social.tagged_dir) / source_id / f"{split}.jsonl"


def dataset_file(cfg: DictConfig, source_id: str, split: str) -> Path:
    """Labelled file for training/eval: tagged output for raw social sources, else processed."""
    ds = cfg.datasets[source_id]
    if ds.format == "social_raw" and split in SOCIAL_TAGGED_SPLITS:
        return tagged_file(cfg, source_id, split)
    return processed_file(cfg, source_id, split)


def levels_file(cfg: DictConfig) -> Path:
    return Path(cfg.paths.raw_dir) / "social" / "levels.json"


def sample_stats_file(cfg: DictConfig) -> Path:
    return Path(cfg.paths.raw_dir) / "social" / "sample_stats.json"


def to_label_file(cfg: DictConfig, lang: str) -> Path:
    return Path(cfg.paths.raw_dir) / "social_gold" / f"to_label_{lang}.jsonl"


def annotated_dir(cfg: DictConfig) -> Path:
    return Path(cfg.paths.raw_dir) / "social_gold" / "annotated"


def label_stats_dir(cfg: DictConfig) -> Path:
    return Path(cfg.paths.output_dir) / "label_stats" / cfg.labels.name
