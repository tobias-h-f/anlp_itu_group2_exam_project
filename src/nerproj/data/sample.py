"""Pure sampling logic: select social posts for LLM tagging and hand-labelling."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass

from nerproj.data.social import pseudonymise
from nerproj.data.tokenize import tokenize

_PLACEHOLDERS = {"<USER>", "<URL>", "<EMAIL>"}
_BOT_MARKERS = ("i am a bot", "this action was performed automatically")


@dataclass
class Post:
    id: str
    source: str
    lang: str
    platform: str
    text: str
    tokens: list[str]
    words: int
    norm: str


class SampleShortfall(ValueError):
    """Not enough posts to meet a sampling target."""


def normalise(text: str) -> str:
    return " ".join(pseudonymise(text).lower().split())


def make_id(source: str, raw_id: str | None, norm: str) -> str:
    if raw_id:
        return raw_id
    return f"{source}-{hashlib.sha1(norm.encode()).hexdigest()[:12]}"


def clean_post(
    text: str,
    lang: str,
    detect: Callable[[str, str], float],
    min_tokens: int,
    max_tokens: int,
    min_lang_conf: float,
) -> tuple[list[str] | None, str]:
    """Return (tokens, "ok") or (None, reason) for a raw post."""
    stripped = text.strip()
    if not stripped:
        return None, "empty"
    if stripped in ("[deleted]", "[removed]"):
        return None, "deleted"
    low = stripped.lower()
    if any(m in low for m in _BOT_MARKERS):
        return None, "bot"
    tokens, _ = tokenize(pseudonymise(stripped))
    real = [t for t in tokens if t not in _PLACEHOLDERS]
    if not real or (len(tokens) - len(real)) * 2 > len(tokens):
        return None, "placeholders"
    if len(tokens) < min_tokens:
        return None, "too_short"
    if len(tokens) > max_tokens:
        return None, "too_long"
    if detect(" ".join(real), lang) < min_lang_conf:
        return None, "language"
    return tokens, "ok"


def unit_hash(*parts: str) -> float:
    digest = hashlib.sha256(":".join(parts).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def dedupe(posts: list[Post]) -> tuple[list[Post], int]:
    seen: set[str] = set()
    kept: list[Post] = []
    for p in posts:
        if p.norm in seen:
            continue
        seen.add(p.norm)
        kept.append(p)
    return kept, len(posts) - len(kept)


def pool_of(post_id: str, seed: int, gold_fraction: float) -> str:
    return "gold" if unit_hash("gold-pool", str(seed), post_id) < gold_fraction else "tag"


def rank_sort(posts: list[Post], seed: int) -> list[Post]:
    return sorted(posts, key=lambda p: unit_hash("rank", str(seed), p.id))


def _lang_of(ranked: dict[str, list[Post]]) -> str:
    for posts in ranked.values():
        if posts:
            return posts[0].lang
    return "?"


def _prefix(posts: list[Post], target: int) -> list[Post]:
    out: list[Post] = []
    total = 0
    for p in posts:
        if total >= target:
            break
        out.append(p)
        total += p.words
    return out


def select_language(
    ranked: dict[str, list[Post]], target_words: int
) -> tuple[dict[str, list[Post]], dict[str, dict]]:
    """Take rank-order prefixes per source, filling a shortfall from the other platform."""
    if len(ranked) != 2:
        raise ValueError(f"expected exactly two sources, got {list(ranked)}")
    t = target_words
    avail = {s: sum(p.words for p in ps) for s, ps in ranked.items()}
    if sum(avail.values()) < 2 * t:
        raise SampleShortfall(
            f"{_lang_of(ranked)}: {sum(avail.values())} of {2 * t} words available"
        )
    a, b = list(ranked)
    others = {a: b, b: a}
    selected: dict[str, list[Post]] = {}
    stats: dict[str, dict] = {}
    for s, other in others.items():
        target = t + max(0, t - avail[other])
        selected[s] = _prefix(ranked[s], min(target, avail[s]))
    for s, other in others.items():
        sel_words = sum(p.words for p in selected[s])
        other_short = max(0, t - sum(p.words for p in selected[other]))
        stats[s] = {
            "available_words": avail[s],
            "target_words": t,
            "selected_words": sel_words,
            "shortfall_words": max(0, t - sel_words),
            "filled_from": other if other_short > 0 else None,
        }
    return selected, stats


def levels(selected: list[Post]) -> dict[str, list[str]]:
    """Nested prefixes reaching 25 %, 50 % and 100 % of the total words."""
    total = sum(p.words for p in selected)
    out: dict[str, list[str]] = {}
    for name, frac in (("1x", 0.25), ("2x", 0.5), ("4x", 1.0)):
        ids: list[str] = []
        cum = 0
        for p in selected:
            if cum >= frac * total:
                break
            ids.append(p.id)
            cum += p.words
        out[name] = ids
    return out


def allocate_gold(
    ranked: dict[str, list[Post]], n_posts: int, n_double: int, seed: int
) -> tuple[list[Post], set[str], dict]:
    """Pick hand-label posts with roughly equal words per platform (reddit first, bsky second)."""
    if len(ranked) != 2:
        raise ValueError(f"expected exactly two sources, got {list(ranked)}")
    reddit, bsky = list(ranked)
    available = len(ranked[reddit]) + len(ranked[bsky])
    if available < n_posts:
        raise SampleShortfall(
            f"{_lang_of(ranked)}: {available} of {n_posts} hand-label posts available"
        )
    mean = {s: sum(p.words for p in ps) / len(ps) if ps else 0.0 for s, ps in ranked.items()}
    denom = mean[reddit] + mean[bsky]
    n_b = round(n_posts * mean[reddit] / denom) if denom else n_posts // 2
    counts = {bsky: n_b, reddit: n_posts - n_b}
    for s, other in ((bsky, reddit), (reddit, bsky)):
        if counts[s] > len(ranked[s]):
            counts[other] += counts[s] - len(ranked[s])
            counts[s] = len(ranked[s])
    posts = ranked[reddit][: counts[reddit]] + ranked[bsky][: counts[bsky]]
    double = set(
        sorted((p.id for p in posts), key=lambda i: unit_hash("double", str(seed), i))[:n_double]
    )
    stats = {
        "counts": counts,
        "words": {s: sum(p.words for p in posts if p.source == s) for s in ranked},
        "n_double": len(double),
    }
    return posts, double, stats


def check_disjoint(tagged: list[Post], gold: list[Post]) -> None:
    bad = sorted({p.id for p in tagged} & {p.id for p in gold})
    if bad:
        raise ValueError(f"posts both tagged and hand-labelled: {bad}")
