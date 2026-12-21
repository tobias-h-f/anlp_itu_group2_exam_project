"""Download OntoNotes 5.0 English (CoNLL-2012, english_v12) and write the CoNLL files we read.

Usage: uv run python tools/fetch_ontonotes.py [out_dir]   (default: data/raw/ontonotes)

Source: Hugging Face `ontonotes/conll2012_ontonotesv5`, config `english_v12`, read from the
Hub's Parquet conversion (the repo's loading script no longer runs on `datasets` >= 4). The
revision is pinned so everyone gets the same bytes. Writes train/dev/test.conll with
`token<TAB>BIO-tag` per line and a blank line between sentences. Documents from sub-collections
without a named-entity layer (UNANNOTATED, all tokens `O`) are skipped; decision 2026-12-06.
See docs/data.md ("Raw data: OntoNotes"). LDC-licensed text: never commit or upload the output.
"""

import sys
from pathlib import Path

from datasets import load_dataset

REPO = "ontonotes/conll2012_ontonotesv5"
PARQUET_COMMIT = "1a9210bf2a14c170510461fa6d59bb3713d8ca5b"  # refs/convert/parquet, 2026-12-06
SPLITS = {"train": "train", "validation": "dev", "test": "test"}
# Sub-collections (document_id prefixes) with no named-entity annotation in english_v12: every
# document in them has 0 entities. Kept out of train and eval (decision 2026-12-06).
UNANNOTATED = ("pt/nt/", "pt/ot/", "wb/sel/", "wb/dev_09_c2e/", "nw/dev_09_c2e/", "nw/p2.5_c2e/")


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/ontonotes")
    out.mkdir(parents=True, exist_ok=True)
    base = f"hf://datasets/{REPO}@{PARQUET_COMMIT}/english_v12"
    for hf_split, name in SPLITS.items():
        ds = load_dataset("parquet", data_files=f"{base}/{hf_split}/0000.parquet", split="train")
        names = ds.features["sentences"].feature["named_entities"].feature.names
        n_docs = n_sents = n_skipped = 0
        with open(out / f"{name}.conll", "w") as f:
            for doc in ds:
                if doc["document_id"].startswith(UNANNOTATED):
                    n_skipped += 1
                    continue
                n_docs += 1
                for sent in doc["sentences"]:
                    for tok, tag in zip(sent["words"], sent["named_entities"]):
                        f.write(f"{tok}\t{names[tag]}\n")
                    f.write("\n")
                    n_sents += 1
        print(
            f"{name}: {n_docs} documents, {n_sents} sentences "
            f"({n_skipped} unannotated documents skipped) -> {out / f'{name}.conll'}"
        )


if __name__ == "__main__":
    main()
