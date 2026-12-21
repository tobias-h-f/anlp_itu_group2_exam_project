"""Rebuild the DaN+ Reddit dev/test sets (labels ship without text) and report every lost post.

Usage, from a Pushshift dump of r/Denmark submissions (`Denmark_submissions.zst` from the
Academic Torrents "Subreddit comments/submissions 2005-06 to 2024-12" torrent, Watchful1):

    TOK="git+https://github.com/erikavaris/tokenizer.git@a7db1d6bb08e9951995d24c821111fa27945440e"
    uv run --no-project --with requests --with zstandard --with "nltk==3.8.1" \
        --with "setuptools<81" --with "$TOK" \
        python tools/fetch_danplus_reddit.py --dump path/to/Denmark_submissions.zst [out_dir]

Without --dump it asks Reddit's API instead (same command; with REDDIT_CLIENT_ID and
REDDIT_CLIENT_SECRET of a "script" app, or keyless public JSON pages, which Reddit often blocks
with 403). Default out_dir: data/raw/danplus.

DaN+ (Plank et al. 2020, bplank/DaNplus, pinned below) ships Reddit annotations as JSON with the
post ID and the two label layers, but no text. Their script (scripts/get_reddit.py) fetched the
posts from Pushshift, which is closed. This script takes the same posts from a Pushshift dump
(the text DaN+ used) or from Reddit's own API (/api/info, 100 IDs per request; posts may have
been edited or deleted since) and then does exactly what theirs did:

- text = f"{title}. {selftext}", emoji/strike-through clean-up, `RedditTokenizer().tokenize`
- two fixes so the tokens match DaN+'s labels (found by comparing lost posts): `r / name` is
  merged into one token `r/name` as in DaN+, and a body that is now [deleted]/[removed] counts
  as empty (DaN+'s labels cover only the title there)
- a post is kept only if it was returned, its text has no "[removed]" token and the number of
  tokens equals the number of labels (their `validate_post`).

Writes `da_reddit_{dev,test}.tsv` (token, outer layer, inner layer; blank line between posts,
the format of the other DaN+ files) and `da_reddit_rebuild_report.json`: per split the number
of posts and outer-layer entities in DaN+, kept and lost, the reason per lost post and the IDs
(no text). Only public post IDs are sent to Reddit. The text is written raw, like the other
DaN+ files; the notebook pseudonymises all DaN+ tokens.
"""

import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import requests

DANPLUS = (
    "https://raw.githubusercontent.com/bplank/DaNplus/7654af4f57154a01cc7fdf2cb5d0868834967656/data"
)
SPLITS = ("dev", "test")
USER_AGENT = "script:danplus-reddit-rebuild:1.0"

# Copied from DaN+ scripts/utils/process.py
STRIP_RE = r"~[0-9]+(\.|,)?[0-9]*~|~|(&amp;#x200B;)"
EMOJI_PATTERNS = {
    ":Norway:": ":regional_indicator_symbol_letter_n: :regional_indicator_symbol_letter_o:",
    ":Denmark:": ":regional_indicator_symbol_letter_d: :regional_indicator_symbol_letter_k:",
    ":man_facepalming_selector:": ":person_facepalming: ‍:male_sign:",
    ":woman_facepalming_selector:": ":person_facepalming: :female_sign:",
}


def merge_subreddits(tokens: list[str]) -> list[str]:
    """DaN+ has `r/France` and `/r/denmark` as one token (tagged MISC); the pinned tokenizer
    splits them into `r / France`. Merge them back."""
    out, i = [], 0
    while i < len(tokens):
        if tokens[i : i + 3] == ["/", "r", "/"] and i + 3 < len(tokens):
            out.append("/r/" + tokens[i + 3])
            i += 4
        elif tokens[i] == "r" and i + 2 < len(tokens) and tokens[i + 1] == "/":
            out.append("r/" + tokens[i + 2])
            i += 3
        else:
            out.append(tokens[i])
            i += 1
    return out


def process_text(text: str, tokenize) -> list[str]:
    for old, new in EMOJI_PATTERNS.items():
        text = text.replace(old, new)
    return merge_subreddits(tokenize(re.sub(STRIP_RE, "", text)))


def post_text(post: dict) -> str:
    """DaN+ text: title + ". " + body. A body that is now [deleted]/[removed] was empty when
    DaN+ fetched it (their labels cover only the title); the token check still applies."""
    body = post.get("selftext") or ""
    if body.strip() in ("[deleted]", "[removed]"):
        body = ""
    return f"{post['title']}. {body}"


def count_entities(layer: str) -> int:
    return sum(tag.startswith("B-") for tag in layer.split(" "))


def check(post: dict | None, tokens: list[str] | None, layer1: list[str]) -> str:
    """Return 'ok' or the reason the post is lost."""
    if post is None:
        return "not_returned"
    if "[removed]" in tokens:
        return "removed"
    if len(tokens) != len(layer1):
        return "token_count_mismatch"
    return "ok"


def reddit_token() -> str | None:
    """OAuth token from a 'script' app, or None (keyless: public JSON pages) without env vars."""
    cid, secret = os.environ.get("REDDIT_CLIENT_ID"), os.environ.get("REDDIT_CLIENT_SECRET")
    if not cid or not secret:
        print("No REDDIT_CLIENT_ID/SECRET: using Reddit's public JSON pages (no key).")
        return None
    r = requests.post(
        "https://www.reddit.com/api/v1/access_token",
        auth=(cid, secret),
        data={"grant_type": "client_credentials"},
        headers={"User-Agent": USER_AGENT},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["access_token"]


def fetch_posts(ids: list[str], token: str | None) -> dict[str, dict]:
    if token:
        url, headers = (
            "https://oauth.reddit.com/api/info",
            {"User-Agent": USER_AGENT, "Authorization": f"bearer {token}"},
        )
    else:
        url, headers = "https://www.reddit.com/api/info.json", {"User-Agent": USER_AGENT}
    posts = {}
    for i in range(0, len(ids), 100):
        batch = ",".join(f"t3_{x}" for x in ids[i : i + 100])
        r = requests.get(url, params={"id": batch}, headers=headers, timeout=30)
        if r.status_code in (403, 429):
            sys.exit(
                f"Reddit refused the request ({r.status_code}). Without a key Reddit may block "
                "scripts; try later, from another network, or with a 'script' app key."
            )
        r.raise_for_status()
        for child in r.json()["data"]["children"]:
            posts[child["data"]["id"]] = child["data"]
        time.sleep(1 if token else 3)
    return posts


def read_dump(path: Path, wanted: set[str]) -> dict[str, dict]:
    """Pick the wanted posts out of a Pushshift submissions dump (zstd-compressed ndjson),
    streamed, never unpacked to disk. Text is kept as Pushshift stored it, like DaN+ got it."""
    import io

    import zstandard

    posts = {}
    with open(path, "rb") as fh:
        reader = zstandard.ZstdDecompressor(max_window_size=2**31).stream_reader(fh)
        for line in io.TextIOWrapper(reader, encoding="utf-8", errors="replace"):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("id") in wanted:
                posts[row["id"]] = {
                    "title": row.get("title", ""),
                    "selftext": row.get("selftext", ""),
                }
    print(f"dump: found {len(posts)}/{len(wanted)} DaN+ posts in {path.name}")
    return posts


def rebuild(annotations: dict, posts: dict, tokenize, out_file: Path) -> dict:
    reasons, lost = Counter(), []
    ents_total = ents_kept = 0
    with open(out_file, "w", encoding="utf-8") as f:
        for key in sorted(annotations, key=int):
            a = annotations[key]
            layer1, layer2 = a["Layer1"].split(" "), a["Layer2"].split(" ")
            n_ents = count_entities(a["Layer1"])
            ents_total += n_ents
            post = posts.get(a["ID"])
            tokens = None if post is None else process_text(post_text(post), tokenize)
            reason = check(post, tokens, layer1)
            reasons[reason] += 1
            if reason != "ok":
                lost.append(
                    {
                        "id": a["ID"],
                        "reason": reason,
                        "n_labels": len(layer1),
                        "n_tokens": None if tokens is None else len(tokens),
                        "entities": n_ents,
                    }
                )
                continue
            ents_kept += n_ents
            for t, l1, l2 in zip(tokens, layer1, layer2, strict=False):
                f.write(f"{t}\t{l1}\t{l2}\n")
            f.write("\n")
    return {
        "posts": len(annotations),
        "kept": reasons["ok"],
        "lost": len(annotations) - reasons["ok"],
        "entities": ents_total,
        "entities_kept": ents_kept,
        "lost_by_reason": {k: v for k, v in reasons.items() if k != "ok"},
        "lost_posts": lost,
    }


def main() -> None:
    try:
        from tokenizer.tokenizer import RedditTokenizer
    except ImportError as e:
        sys.exit(
            f"Reddit tokenizer missing ({e}); "
            "run with the `uv run --with ...` line in the docstring."
        )
    tokenize = RedditTokenizer().tokenize
    args = sys.argv[1:]
    dump = None
    if "--dump" in args:
        i = args.index("--dump")
        dump = Path(args[i + 1])
        del args[i : i + 2]
    out = Path(args[0] if args else "data/raw/danplus")
    out.mkdir(parents=True, exist_ok=True)

    annotations = {}
    for split in SPLITS:
        r = requests.get(f"{DANPLUS}/reddit_anno_{split}.json", timeout=30)
        r.raise_for_status()
        annotations[split] = r.json()
    if dump:
        wanted = {a["ID"] for anns in annotations.values() for a in anns.values()}
        all_posts = read_dump(dump, wanted)
    else:
        token = reddit_token()

    report = {
        "danplus_commit": DANPLUS.split("/")[-2],
        "text_source": f"pushshift dump {dump.name}" if dump else "reddit api",
        "splits": {},
    }
    for split in SPLITS:
        ids = [a["ID"] for a in annotations[split].values()]
        posts = (
            {i: all_posts[i] for i in ids if i in all_posts} if dump else fetch_posts(ids, token)
        )
        annotations_split = annotations[split]
        report["splits"][split] = s = rebuild(
            annotations_split, posts, tokenize, out / f"da_reddit_{split}.tsv"
        )
        print(
            f"{split}: kept {s['kept']}/{s['posts']} posts, {s['entities_kept']}/{s['entities']} "
            f"entities | lost: {s['lost_by_reason'] or 'none'}"
        )

    path = out / "da_reddit_rebuild_report.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"report -> {path}")


if __name__ == "__main__":
    main()
