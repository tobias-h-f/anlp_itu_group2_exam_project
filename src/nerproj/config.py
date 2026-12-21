"""Config helpers: label sets, Hydra entry decorator, compose for tests/notebooks."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import hydra
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from nerproj.data.schema import Span


@dataclass
class LabelSet:
    name: str
    labels: dict[str, str]
    """label -> natural-language prompt given to GLiNER / the tagging LLM."""
    from_ontonotes: dict[str, str | None]
    """OntoNotes label -> label in this set (None = drop)."""

    def convert(self, spans: list[Span]) -> tuple[list[Span], int]:
        kept, dropped = [], 0
        for s, e, label in spans:
            target = self.from_ontonotes.get(label)
            if target is None:
                dropped += 1
            else:
                kept.append((s, e, target))
        return kept, dropped


def load_label_set(node: DictConfig) -> LabelSet:
    d = OmegaConf.to_container(node, resolve=True)
    labels = dict(d["labels"])
    mapping = d.get("from_ontonotes") or {k: k for k in labels}
    return LabelSet(name=d["name"], labels=labels, from_ontonotes=dict(mapping))


CONFIG_DIR = str(
    Path(os.environ.get("NERPROJ_CONFIG_DIR", Path(__file__).resolve().parents[2] / "configs"))
)


def compose_config(overrides: list[str] | tuple[str, ...] = ()) -> DictConfig:
    """Compose the Hydra config without running a Hydra app (tests, notebooks)."""
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.3"):
        return compose(config_name="config", overrides=list(overrides))


def hydra_main(fn: Callable[[DictConfig], None]) -> Callable[[], None]:
    """Decorate a command entry point: `nerproj-xxx key=value ...`."""
    return hydra.main(version_base="1.3", config_path=CONFIG_DIR, config_name="config")(fn)
