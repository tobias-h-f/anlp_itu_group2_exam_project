"""Bring spans in line with the OntoNotes 5.0 conventions (decision 2026-12-06).

Mechanical rules only, each counted, so the report can say how much they changed. The rules
and the OntoNotes counts behind them are in docs/annotation_guide.md ("Checked against
OntoNotes"). Applied to DANSK in nerproj-prepare (`conventions: true` in its dataset config)
and to every LLM answer in nerproj-tag. Never applied to OntoNotes (the reference) or to the
hand labels (corrected by hand, see TODO.md).

What rules cannot fix: entities the source missed or labelled wrongly.
"""

from __future__ import annotations

import re
from collections import Counter

from nerproj.data.schema import Example

HOLIDAYS = {
    # Danish
    "jul", "julen", "jule", "juleaften", "juledag", "juledagen", "nytår", "nytåret",
    "nytårsaften", "nytårsdag", "påske", "påsken", "påskedag", "pinse", "pinsen", "halloween",
    "fastelavn", "sankthans", "sankthansaften", "mortensaften", "valentinsdag", "allehelgen",
    "juleferien", "påskeferien", "sommerferien", "vinterferien", "efterårsferien",
    # English
    "christmas", "christmas eve", "christmas day", "xmas", "easter", "easter sunday",
    "thanksgiving", "thanksgiving day", "new year", "new year 's",
    "new year 's eve", "new year 's day", "new years", "new years eve", "hanukkah", "ramadan",
    "eid", "valentine 's day", "memorial day", "labor day", "christmas holidays",
}  # fmt: skip
"""Recurring holidays and holiday periods: DATE in OntoNotes. Chinese New Year as a festival
and one-off events stay EVENT, so they are not listed."""

PLATFORMS = {
    "facebook", "twitter", "instagram", "youtube", "tiktok", "reddit", "bluesky", "snapchat",
    "linkedin", "discord", "twitch", "whatsapp", "messenger", "threads", "mastodon", "netflix",
    "spotify", "hbo", "hbo max", "disney+", "viaplay", "google", "google maps", "gmail",
    "wikipedia", "amazon", "ebay", "dba", "chatgpt", "uber", "airbnb", "mobilepay", "steam",
}  # fmt: skip
"""Online services: ORG, because OntoNotes' PRODUCT is objects, not services."""

ARTICLES = {"the", "den"}
CAPITAL_ARTICLES = {"The", "Den", "Det"}
NAME_LABELS = {"ORG", "FAC", "EVENT", "LAW", "PRODUCT"}
"""`the` goes inside multi-word names of these types. Not GPE (inside only if the name
carries it), NORP (always outside) or WORK_OF_ART (inside only if part of the title)."""
NUMERIC_LABELS = {"CARDINAL", "MONEY", "QUANTITY", "PERCENT", "DATE", "TIME"}
APPROX_ONE = {"about", "almost", "nearly", "around", "approximately", "roughly", "omkring",
              "cirka", "næsten", "knap", "mindst", "ca."}  # fmt: skip
APPROX_TWO = {
    ("ca", "."), ("more", "than"), ("less", "than"), ("fewer", "than"), ("mere", "end"),
    ("mindre", "end"), ("at", "least"), ("up", "to"), ("op", "til"),
}  # fmt: skip
NUMBER_WORDS = {
    "a", "an", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "twenty", "thirty", "fifty", "hundred", "thousand", "million", "half",
    "dozen", "en", "et", "ét", "én", "to", "tre", "fire", "fem", "seks", "syv", "otte", "ni",
    "ti", "tolv", "tyve", "halvtreds", "hundrede", "tusind", "halv", "halvanden",
}  # fmt: skip
SENTENCE_END = {".", "!", "?", ":", "…", '"', "“", "”", "(", "-", "–"}
DANISH_RELATIVE_ADVERBS = {"i", "igår", "idag", "imorgen", "iaftes", "nu"}
"""A date span starting with these after `den` means `den` is a pronoun (`købte den i går`)."""


def _is_number(token: str) -> bool:
    return bool(re.search(r"\d", token)) or token.lower() in NUMBER_WORDS


def normalise(ex: Example, labels: set[str]) -> tuple[Example, Counter]:
    """Return a copy of `ex` with the conventions applied, and how often each rule fired.

    A rule only fires if every label it produces or needs is in `labels`, and a span never
    grows into a token that is already part of another span.
    """
    toks = ex.tokens
    lower = [t.lower() for t in toks]
    spans: list[list] = [list(s) for s in ex.spans]
    counts: Counter = Counter()

    def free(i: int, me: list) -> bool:
        return 0 <= i < len(toks) and not any(o is not me and o[0] <= i <= o[1] for o in spans)

    for sp in spans:
        start, end, label = sp
        text = " ".join(lower[start : end + 1])
        bare = re.sub(r"^(the|den) ", "", text)

        if label == "EVENT" and "DATE" in labels and bare in HOLIDAYS:
            sp[2] = label = "DATE"
            counts["holiday_event_to_date"] += 1
        elif label == "PRODUCT" and "ORG" in labels and text in PLATFORMS:
            sp[2] = label = "ORG"
            counts["platform_product_to_org"] += 1

        prev = start - 1
        if label in NUMERIC_LABELS and _is_number(toks[start]):
            if prev >= 1 and (lower[prev - 1], lower[prev]) in APPROX_TWO and free(prev, sp) \
                    and free(prev - 1, sp):  # fmt: skip
                sp[0] = start = prev - 1
                counts["approximation_into_number"] += 1
                continue
            if free(prev, sp) and lower[prev] in APPROX_ONE:
                sp[0] = start = prev
                counts["approximation_into_number"] += 1
                continue

        if label == "DATE" and free(prev, sp) and lower[prev] in ARTICLES:
            if not (lower[prev] == "den" and lower[start] in DANISH_RELATIVE_ADVERBS):
                sp[0] = start = prev
                counts["article_into_date"] += 1
            continue

        mid_sentence = prev >= 1 and toks[prev - 1] not in SENTENCE_END
        if free(prev, sp) and toks[prev] in CAPITAL_ARTICLES and mid_sentence and end == start \
                and label in NAME_LABELS | {"GPE"}:  # fmt: skip
            sp[0] = start = prev
            counts["capital_article_into_name"] += 1
        elif label in NAME_LABELS and free(prev, sp) and toks[prev] == "the" and end > start:
            sp[0] = start = prev
            counts["article_into_name"] += 1
        elif label in NAME_LABELS and toks[start] == "the" and end == start + 1:
            sp[0] = start + 1
            counts["article_out_of_one_word_name"] += 1

    out = [(s, e, lab) for s, e, lab in spans]
    return Example(ex.id, ex.source, ex.lang, list(toks), sorted(out)), counts


def normalise_all(examples: list[Example], labels: set[str]) -> tuple[list[Example], dict]:
    total: Counter = Counter()
    out = []
    for ex in examples:
        new, counts = normalise(ex, labels)
        out.append(new)
        total.update(counts)
    return out, dict(sorted(total.items()))
