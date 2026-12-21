"""nerproj-import-gold: validate hand-labelled files and write the social_gold test set.

Reads `raw/social_gold/annotated/*.jsonl` (the HTML tool's output), checks them against the
`to_label_<lang>.jsonl` master files, computes human-human agreement on double-annotated posts,
lists posts that need adjudication and writes `social_gold.jsonl` (unified format).
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path

from omegaconf import DictConfig

from nerproj.config import hydra_main
from nerproj.data.paths import annotated_dir, to_label_file
from nerproj.data.schema import Example, validate, write_jsonl
from nerproj.data.sources import ONTONOTES
from nerproj.eval.metrics import span_scores
from nerproj.tracking.wandb_io import init_run

log = logging.getLogger(__name__)

LANGS = ("da", "en")
ADJUDICATED = "adjudicated"


def _read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _check_spans(name: str, row: dict) -> list[tuple[int, int, str]]:
    pid = row["id"]
    ex = Example.from_json(row)
    try:
        validate(ex, ONTONOTES)
    except ValueError as e:
        raise ValueError(f"{name}: post {e}") from None
    spans = sorted(ex.spans)
    for prev, cur in zip(spans, spans[1:], strict=False):
        if cur[0] <= prev[1]:
            raise ValueError(f"{name}: {pid}: overlapping spans {prev} and {cur}")
    return spans


def _load_annotated(cfg: DictConfig, master: dict[str, dict]) -> dict[str, dict[str, dict]]:
    """Return {post id: {annotator: row}}, validated."""
    versions: dict[str, dict[str, dict]] = defaultdict(dict)
    for path in sorted(annotated_dir(cfg).glob("*.jsonl")):
        for row in _read_rows(path):
            pid = row.get("id")
            if pid not in master:
                raise ValueError(f"{path.name}: {pid}: id not in any to_label file")
            if row["tokenized_text"] != master[pid]["tokenized_text"]:
                raise ValueError(f"{path.name}: {pid}: tokens differ from the to_label file")
            annotator = row.get("annotator")
            if not isinstance(annotator, str) or not annotator.strip():
                raise ValueError(f"{path.name}: {pid}: annotator is empty")
            row["ner"] = [list(s) for s in _check_spans(path.name, row)]
            if annotator in versions[pid]:
                raise ValueError(f"{path.name}: {pid}: annotator {annotator!r} labelled it twice")
            versions[pid][annotator] = row
    return versions


def _spans(row: dict) -> set[tuple[int, int, str]]:
    return {(int(s), int(e), str(lab)) for s, e, lab in row["ner"]}


def run_import_gold(cfg: DictConfig) -> dict:
    master: dict[str, dict] = {}
    for lang in LANGS:
        path = to_label_file(cfg, lang)
        if path.exists():
            for row in _read_rows(path):
                master[row["id"]] = row
    if not master:
        raise FileNotFoundError(
            f"no to_label_<lang>.jsonl under {to_label_file(cfg, 'da').parent}; run nerproj-sample"
        )
    versions = _load_annotated(cfg, master)

    gold: list[Example] = []
    missing: list[str] = []
    pairs: dict[str, tuple[list, list]] = defaultdict(lambda: ([], []))
    to_adjudicate: list[dict] = []
    for pid in sorted(master):
        m = master[pid]
        vs = versions.get(pid, {})
        human = sorted(a for a in vs if a != ADJUDICATED)
        if not human:
            missing.append(pid)
            continue
        if m["double"] and len(human) > 2:
            raise ValueError(f"{pid}: double post has {len(human)} annotators: {human}")
        if not m["double"] and len(human) > 1:
            raise ValueError(f"{pid}: not a double post but labelled by {human}")
        if len(human) == 2:
            a, b = (vs[h] for h in human)
            pairs[m["lang"]][0].append(sorted(_spans(a)))
            pairs[m["lang"]][1].append(sorted(_spans(b)))
            if _spans(a) != _spans(b) and ADJUDICATED not in vs:
                to_adjudicate += [a, b]
        final = vs.get(ADJUDICATED) or vs[human[0]]
        gold.append(Example.from_json({**m, "ner": final["ner"]}))

    agreement = {lang: span_scores(g, p).micro_f1 for lang, (g, p) in sorted(pairs.items()) if g}
    out_dir = to_label_file(cfg, "da").parent
    write_jsonl(Path(cfg.datasets.social_gold.paths.test), gold)
    with (out_dir / "to_adjudicate.jsonl").open("w", encoding="utf-8") as f:
        for r in to_adjudicate:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "agreement.json").write_text(
        json.dumps(agreement, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    result = {
        "labelled": len(gold),
        "missing": missing,
        "agreement": agreement,
        "to_adjudicate": len(to_adjudicate) // 2,
    }
    log.info("import-gold: %s", {**result, "missing": len(missing)})
    run = init_run(cfg, "import_gold")
    try:
        run.summary.update(
            {
                "labelled": result["labelled"],
                "missing": len(missing),
                "to_adjudicate": result["to_adjudicate"],
                **{f"agreement/{k}": v for k, v in agreement.items()},
            }
        )
    finally:
        run.finish()
    return result


@hydra_main
def main(cfg: DictConfig) -> None:
    run_import_gold(cfg)
