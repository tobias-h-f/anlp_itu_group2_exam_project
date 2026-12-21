"""Model predictions as token spans."""

from __future__ import annotations

from typing import Protocol

from nerproj.config import LabelSet
from nerproj.data.schema import Example, Span
from nerproj.data.tokenize import char_span_to_tokens


class Predictor(Protocol):
    def predict(self, examples: list[Example]) -> list[list[Span]]: ...


def join_tokens(tokens: list[str]) -> tuple[str, list[tuple[int, int]]]:
    offsets, pos = [], 0
    for tok in tokens:
        offsets.append((pos, pos + len(tok)))
        pos += len(tok) + 1
    return " ".join(tokens), offsets


class GlinerPredictor:
    """Runs GLiNER with the label *prompts* and maps answers back to label names and tokens."""

    def __init__(self, model_path: str, labels: LabelSet, threshold: float, batch_size: int = 8,
                 model=None):  # fmt: skip
        if model is None:
            from gliner import GLiNER

            model = GLiNER.from_pretrained(model_path)
        self.model = model
        self.prompt_to_label = {prompt: name for name, prompt in labels.labels.items()}
        self.threshold = threshold
        self.batch_size = batch_size

    def predict(self, examples: list[Example]) -> list[list[Span]]:
        joined = [join_tokens(ex.tokens) for ex in examples]
        raw = self.model.inference(
            [text for text, _ in joined],
            list(self.prompt_to_label),
            threshold=self.threshold,
            batch_size=self.batch_size,
        )
        out = []
        for (_, offsets), ents in zip(joined, raw, strict=True):
            spans = []
            for ent in ents:
                tok = char_span_to_tokens(offsets, ent["start"], ent["end"])
                label = self.prompt_to_label.get(ent["label"])
                if tok is not None and label is not None:
                    spans.append((*tok, label))
            out.append(sorted(set(spans)))
        return out
