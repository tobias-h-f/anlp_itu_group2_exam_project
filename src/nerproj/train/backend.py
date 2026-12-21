"""Training backend. GLiNER-specific code lives only here (and in eval/predict.py)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Protocol

from omegaconf import DictConfig

from nerproj.config import LabelSet, load_label_set
from nerproj.data.schema import Example
from nerproj.eval.predict import GlinerPredictor, Predictor
from nerproj.train.schedule import Stage


class TrainBackend(Protocol):
    def train_stage(self, init_path: str, examples: list[Example], stage: Stage, out_dir: Path,
                    seed: int) -> Path: ...  # fmt: skip

    def predictor(self, model_path: str) -> Predictor: ...


def to_gliner_records(examples: list[Example], labels: LabelSet) -> list[dict]:
    """GLiNER learns the label *text*; use the same prompts that prediction passes in."""
    return [
        {"tokenized_text": ex.tokens,
         "ner": [[s, e, labels.labels[label]] for s, e, label in ex.spans]}
        for ex in examples
    ]  # fmt: skip


class GlinerTrainBackend:
    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.labels = load_label_set(cfg.labels)

    def train_stage(self, init_path, examples, stage, out_dir, seed):
        import torch
        import wandb
        from gliner import GLiNER

        model = GLiNER.from_pretrained(init_path)
        m = self.cfg.model
        with tempfile.TemporaryDirectory(dir=self.cfg.paths.output_dir) as scratch:
            model.train_model(
                train_dataset=to_gliner_records(examples, self.labels),
                eval_dataset=None,
                freeze_components=list(m.freeze_components) or None,
                output_dir=scratch,
                learning_rate=stage.lr,
                per_device_train_batch_size=stage.batch_size,
                max_steps=stage.steps,
                warmup_ratio=m.warmup_ratio,
                weight_decay=m.weight_decay,
                negatives=m.negatives,
                bf16=m.bf16,
                use_cpu=not torch.cuda.is_available(),
                save_strategy="no",
                logging_steps=max(1, min(50, stage.steps // 10)),
                dataloader_num_workers=0,
                seed=seed,
                report_to="wandb" if wandb.run is not None else "none",
            )
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(out_dir))
        return out_dir

    def predictor(self, model_path):
        return GlinerPredictor(model_path, self.labels, self.cfg.model.threshold,
                               self.cfg.eval.batch_size)  # fmt: skip
