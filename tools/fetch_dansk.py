"""Download DANSK (Danish NER, OntoNotes types) and write the JSONL files we read.

Usage: uv run python tools/fetch_dansk.py [out_dir]   (default: data/raw/dansk)

Source: Hugging Face `chcaa/dansk-ner` (Enevoldsen et al. 2024, CC BY-SA 4.0), revision
pinned so everyone gets the same bytes. Writes train/dev/test.jsonl with one
`{"text", "ents": [{"end", "label", "start"}]}` object per line (character offsets), the
`char_spans` format of `configs/datasets/dansk.yaml`. All other columns (tokens, sentences,
DAGW source/domain) are dropped. See docs/data.md ("Raw data: DANSK").
"""

import json
import sys
from pathlib import Path

from datasets import load_dataset

REPO = "chcaa/dansk-ner"
COMMIT = "8ee5bdd02f9240799520e865c6b3877cd0d6684f"  # main, last modified 2024-07-01
SPLITS = ("train", "dev", "test")


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/dansk")
    out.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        url = f"hf://datasets/{REPO}@{COMMIT}/data/{split}-00000-of-00001.parquet"
        ds = load_dataset("parquet", data_files=url, split="train")
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for row in ds:
                rec = {"text": row["text"], "ents": row["ents"]}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{split}: {len(ds)} examples -> {out / f'{split}.jsonl'}")


if __name__ == "__main__":
    main()
