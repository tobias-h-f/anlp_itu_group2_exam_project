"""One tokenizer for every source, so train and eval token boundaries always agree."""

from __future__ import annotations

import re

# Same word splitting as GLiNER's default splitter (so its predicted char offsets land on our
# token edges), plus <PLACEHOLDER> tokens kept whole.
_TOKEN_RE = re.compile(r"<[A-Z]+>|\w+(?:[-_]\w+)*|\S", re.UNICODE)


def tokenize(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    tokens, offsets = [], []
    for m in _TOKEN_RE.finditer(text):
        tokens.append(m.group())
        offsets.append((m.start(), m.end()))
    return tokens, offsets


def char_span_to_tokens(
    offsets: list[tuple[int, int]], start_char: int, end_char: int
) -> tuple[int, int] | None:
    """Map a character span to (start_tok, end_tok inclusive); None unless it hits token edges."""
    starts = {s: i for i, (s, _) in enumerate(offsets)}
    ends = {e: i for i, (_, e) in enumerate(offsets)}
    if start_char in starts and end_char in ends and starts[start_char] <= ends[end_char]:
        return starts[start_char], ends[end_char]
    return None
