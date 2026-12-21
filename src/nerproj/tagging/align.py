"""Turn LLM entity strings into token spans of the (already tokenised) post."""

from __future__ import annotations

from nerproj.data.schema import Span
from nerproj.data.tokenize import tokenize


def _occurrences(tokens: list[str], needle: list[str]) -> list[int]:
    n = len(needle)
    return [i for i in range(len(tokens) - n + 1) if n and tokens[i : i + n] == needle]


def _suffixed(tokens: list[str], needle: list[str]) -> list[tuple[int, str]]:
    """Occurrences where the needle's last token is only the start (or, for a one-token needle,
    the end) of a longer token: a hyphen compound (`Brøndby` in `Brøndby-fans`, `Jewish` in
    `anti-Jewish`) or a Danish genitive (`Danmark` in `Danmarks`). The guide labels the whole
    token in both cases; the LLM often answers with the bare name."""
    n, last = len(needle), needle[-1] if needle else ""
    found = []
    for i in range(len(tokens) - n + 1):
        if not n or tokens[i : i + n - 1] != needle[:-1]:
            continue
        tok = tokens[i + n - 1]
        if tok.startswith(last + "-") or (n == 1 and tok.endswith("-" + last)):
            found.append((i, "compound"))
        elif tok == last + "s":
            found.append((i, "genitive"))
    return found


def align_entities(
    tokens: list[str], ents: list[tuple[str, str]], labels: set[str]
) -> tuple[list[Span], dict]:
    """Label every token-boundary occurrence; on overlap keep the longer span (ties: first)."""
    stats = {"not_found": 0, "unknown_label": 0, "overlap_dropped": 0, "compound": 0,
             "genitive": 0}  # fmt: skip
    candidates: list[Span] = []
    for text, label in ents:
        if label not in labels:
            stats["unknown_label"] += 1
            continue
        needle, _ = tokenize(text)
        starts = _occurrences(tokens, needle)
        if not starts:
            fallback = _suffixed(tokens, needle)
            for _, kind in fallback:
                stats[kind] += 1
            starts = [i for i, _ in fallback]
        if not starts:
            stats["not_found"] += 1
        candidates.extend((s, s + len(needle) - 1, label) for s in starts)

    kept: list[Span] = []
    taken: set[int] = set()
    for span in sorted(dict.fromkeys(candidates), key=lambda sp: (-(sp[1] - sp[0]), sp[0])):
        cells = set(range(span[0], span[1] + 1))
        if cells & taken:
            stats["overlap_dropped"] += 1
            continue
        kept.append(span)
        taken |= cells
    return sorted(kept), stats
