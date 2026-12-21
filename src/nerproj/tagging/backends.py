"""LLM backends. Anything with `.id` and `.complete(prompt) -> str` works."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from typing import Protocol

from omegaconf import DictConfig, OmegaConf


class Tagger(Protocol):
    id: str

    def complete(self, prompt: str) -> str: ...


class FakeTagger:
    """Test/dev double: answers from a function (or returns no entities). Counts calls."""

    def __init__(self, respond: Callable[[str], str] | None = None, id: str = "fake"):
        self.id = id
        self._respond = respond or (lambda prompt: '{"entities": []}')
        self.calls = 0
        self._lock = threading.Lock()

    def complete(self, prompt: str) -> str:
        with self._lock:
            self.calls += 1
        return self._respond(prompt)


class OpenAICompatTagger:
    """Any OpenAI-compatible chat endpoint (hosted API, vLLM, Ollama, llama.cpp server)."""

    def __init__(self, model: str, base_url: str | None, api_key_env: str | None,
                 temperature: float, id: str, extra_body: dict | None = None,
                 response_format: dict | None = None,
                 max_tokens: int | None = None):  # fmt: skip
        from openai import OpenAI

        key = os.environ.get(api_key_env) if api_key_env else None
        self.client = OpenAI(base_url=base_url, api_key=key or "not-needed")
        self.model = model
        self.temperature = temperature
        self.id = id
        self.extra_body = extra_body
        self.response_format = response_format or {"type": "json_object"}
        self.max_tokens = max_tokens

    def complete(self, prompt: str) -> str:
        kwargs = {} if self.extra_body is None else {"extra_body": self.extra_body}
        if self.max_tokens is not None:
            kwargs["max_tokens"] = self.max_tokens
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
            response_format=self.response_format,
            **kwargs,
        )
        return resp.choices[0].message.content or ""


def entity_schema(labels: list[str]) -> dict:
    """OpenAI-style `json_schema` response format: vLLM constrains decoding to it, so every
    answer is valid JSON with known labels (entity text is still free; alignment checks it)."""
    entity = {
        "type": "object",
        "properties": {"text": {"type": "string", "minLength": 1},
                       "label": {"type": "string", "enum": labels}},
        "required": ["text", "label"],
        "additionalProperties": False,
    }  # fmt: skip
    schema = {
        "type": "object",
        "properties": {"entities": {"type": "array", "items": entity}},
        "required": ["entities"],
        "additionalProperties": False,
    }
    return {"type": "json_schema", "json_schema": {"name": "entities", "strict": True,
                                                   "schema": schema}}  # fmt: skip


def make_tagger(cfg: DictConfig) -> Tagger:
    t = cfg.tagger
    if t.backend == "fake":
        return FakeTagger(id=t.name)
    if t.backend == "openai_compat":
        extra = t.get("extra_body")
        if extra is not None:
            extra = OmegaConf.to_container(extra, resolve=True)
        fmt = entity_schema(list(cfg.labels.labels)) if t.get("json_schema", False) else None
        return OpenAICompatTagger(
            t.model,
            t.base_url,
            t.api_key_env,
            t.temperature,
            id=t.name,
            extra_body=extra,
            response_format=fmt,
            max_tokens=t.get("max_tokens"),
        )
    raise ValueError(f"unknown tagger backend {t.backend!r}")
