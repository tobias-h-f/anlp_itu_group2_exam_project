"""Training schedules: ordered stages, each with its own data mixture."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from omegaconf import DictConfig

from nerproj.data.schema import Example


@dataclass
class Stage:
    name: str
    mixture: dict[str, float]
    steps: int
    batch_size: int
    lr: float


def parse_schedule(cfg: DictConfig) -> tuple[str, list[Stage]]:
    """Return (init_from, stages); validates datasets, weights and stage names."""
    stages = []
    for s in cfg.schedule.stages:
        mixture = {str(k): float(v) for k, v in s.mixture.items()}
        for name, weight in mixture.items():
            if name not in cfg.datasets:
                raise ValueError(f"stage {s.name!r}: unknown dataset {name!r}")
            if cfg.datasets[name].get("eval_only", False):
                raise ValueError(
                    f"stage {s.name!r}: {name!r} is eval-only and cannot be trained on"
                )
            if weight <= 0:
                raise ValueError(f"stage {s.name!r}: weight for {name!r} must be > 0")
        stages.append(Stage(str(s.name), mixture, int(s.steps), int(s.batch_size), float(s.lr)))
    names = [s.name for s in stages]
    if len(set(names)) != len(names):
        raise ValueError(f"stage names must be unique: {names}")
    return str(cfg.schedule.init_from), stages


def _allocate(mixture: dict[str, float], total: int) -> dict[str, int]:
    """Largest-remainder rounding of normalised weights to integer counts summing to total."""
    norm = sum(mixture.values())
    exact = {k: total * w / norm for k, w in mixture.items()}
    counts = {k: math.floor(v) for k, v in exact.items()}
    by_remainder = sorted(exact, key=lambda k: (-(exact[k] - counts[k]), k))
    for k in by_remainder[: total - sum(counts.values())]:
        counts[k] += 1
    return counts


def sample_stage(
    stage: Stage, pools: dict[str, list[Example]], seed: int
) -> tuple[list[Example], dict[str, int]]:
    """Exactly steps * batch_size examples, sampled with replacement per dataset, shuffled."""
    for name in stage.mixture:
        if not pools.get(name):
            raise ValueError(f"stage {stage.name!r}: dataset {name!r} has no examples")
    counts = _allocate(stage.mixture, stage.steps * stage.batch_size)
    rng = random.Random(f"{seed}:{stage.name}")
    sampled = [ex for name, n in counts.items() for ex in rng.choices(pools[name], k=n)]
    rng.shuffle(sampled)
    return sampled, counts
