# Danish NER with LLM-labelled social media data

Exam project, Advanced NLP, ITU (group 2). We fine-tune multilingual GLiNER
(`urchade/gliner_multi-v2.1`) for Danish named entity recognition and test whether Reddit and
Bluesky posts labelled by an LLM (Gemma 4 31B) help on social media. Evaluation is on DaN+
(news, Twitter, Arto, Reddit) with four labels: person, location, organization, miscellaneous.

The method and results are described in the report. This repository holds the notebooks that
produced them, plus the code and prompt they use.

## Contents

| Folder | What it is |
|---|---|
| `notebooks/` | The experiments, one notebook per phase (table below) |
| `src/nerproj/`, `configs/` | The `nerproj` Python package used by notebooks 0, 1 and 4: data preparation, sampling, LLM tagging, evaluation |
| `prompts/tag_v1.txt` | The prompt Gemma tagged the posts with |
| `tools/` | Download scripts (DANSK, DaN+ Reddit) and the hand-labelling tool (`annotate.html`) |
| `pyproject.toml`, `uv.lock` | Pinned Python environment for the `nerproj` package (Python 3.11, installed with `uv`) |

## The notebooks

Run them in this order. All of them are written for Google Colab with Google Drive mounted.
`notebooks/README.md` has more detail: dates, what each one wrote, and where.

| # | Notebook | What it does | Runtime |
|---|---|---|---|
| 0 | `0_data_preparation.ipynb` | How the training and evaluation files were built and uploaded to Drive (a record of terminal commands) | Local terminal or Colab CPU |
| 1 | `1_llm_tagging_colab.ipynb` | Samples Reddit/Bluesky posts and tags them with Gemma 4 31B through vLLM (the silver data) | Colab A100 40 GB |
| 2 | `2_round1_sources.ipynb` | Round 1: GLiNER fine-tuned on each source alone (DANSK, DaN+ news, Reddit, Bluesky) and all four mixed | Colab GPU |
| 3 | `3_round2_staged_training.ipynb` | Round 2: staged training (gold → silver, silver → gold, with/without replay, gold → gold control) | Colab GPU |
| 4 | `4_gemma_vs_hand_labels_colab.ipynb` | Gemma tags the hand-labelled posts and is scored against them (the report uses the 400 Danish posts) | Colab A100 40 GB |
| 5 | `5_error_analysis.ipynb` | Error analysis on DaN+ dev; section 8 is the final, one-time run on DaN+ test | Colab CPU or GPU |
| 6 | `6_span_adv_score.ipynb` | Annotator agreement (Cohen's kappa, span F1) and span-level scores of the final models | Local, CPU |

## Data

**No data is in this repository.** The notebooks read and write it on Google Drive.

| Data | Where it comes from |
|---|---|
| DANSK | `uv run python tools/fetch_dansk.py` (Hugging Face `chcaa/dansk-ner`, pinned revision, CC BY-SA 4.0) |
| DaN+ news, Twitter, Arto | Downloaded by the notebooks (pinned commit of `bplank/DaNplus`) |
| DaN+ Reddit dev/test | DaN+ ships these labels without text. `tools/fetch_danplus_reddit.py` rebuilds them from a Pushshift dump of r/Denmark; usage is at the top of the script |
| Reddit/Bluesky posts | Sampled by notebook 1 (`nerproj-sample`) from public Hugging Face datasets at pinned revisions (`configs/sample/default.yaml`), then pseudonymised |
| Gemma's labels | Made by notebook 1. Gemma's answers are cached, so with the cache the tagged files can be rebuilt without a GPU |
| Our 400 Danish hand-labelled posts | **Not public** (posts by real users, GDPR). Needed only by notebook 4 and `6_span_adv_score.ipynb` |

## Google Drive layout

The notebooks use two folders in `MyDrive`. Create them as below. ✎ marks files you upload
yourself; everything else is written by a notebook. Paths can be changed in each notebook's
settings cell: `DRIVE_ROOT` (notebooks 1, 4) and `ROOT` (notebooks 2, 3, 5).

```
MyDrive/
├── nerproj/                                   # notebooks 1 and 4 (DRIVE_ROOT)
│   ├── data/
│   │   ├── raw/
│   │   │   ├── dansk/{train,dev,test}.jsonl            ✎ from tools/fetch_dansk.py (notebook 1)
│   │   │   ├── danplus/da_{twitter,arto}_test.tsv        notebook 1 (DaN+ check before tagging)
│   │   │   ├── social/{reddit,bsky}_{da,en}.jsonl        notebook 1 (sampled posts)
│   │   │   └── social_gold/
│   │   │       ├── to_label_{da,en}.jsonl                notebook 1 (posts to hand-label)
│   │   │       └── social_gold.jsonl                   ✎ the hand-labelled posts (notebook 4)
│   │   ├── processed/ontonotes18/<source>/               notebooks 1, 4 (nerproj-prepare)
│   │   ├── tagged/ontonotes18/gemma4_31b_v1/<source>/    notebooks 1, 4 (nerproj-tag)
│   │   └── cache/tagger/                                 Gemma's answers; tagging resumes from here
│   └── outputs/                                          logs (vLLM, Hydra)
│
└── gliner_dansk/                              # notebooks 2, 3 and 5 (ROOT)
    ├── data/
    │   ├── reddit_da_train.jsonl    ✎ = nerproj/data/tagged/ontonotes18/gemma4_31b_v1/reddit_da/train.jsonl
    │   ├── bsky_da_train.jsonl      ✎ = nerproj/data/tagged/ontonotes18/gemma4_31b_v1/bsky_da/train.jsonl
    │   ├── dansk_train.jsonl        ✎ = nerproj/data/processed/ontonotes18/dansk/train.jsonl
    │   ├── da_reddit_dev.tsv        ✎ from tools/fetch_danplus_reddit.py
    │   ├── da_reddit_test.tsv       ✎ from tools/fetch_danplus_reddit.py
    │   └── danplus/                   notebook 2 downloads DaN+ news, Twitter, Arto here
    ├── results_danplus/               notebook 2 (round 1 runs; best_model/ is the best over both rounds)
    ├── results_round2/                notebook 3 (round 2 runs, kept and stage-1 models)
    ├── results_analysis/              notebook 5 (dev predictions, bootstrap, error CSVs)
    └── results_test/                  notebook 5, section 8 (the one-time DaN+ test run)
```

The five ✎ files in `gliner_dansk/data/` are copies of notebook 1's output under new names, plus
the rebuilt DaN+ Reddit files. Notebook 0 lists the exact commands.

Run order matters: notebook 3 reads round 1's results from `results_danplus/`, and notebook 5
reads the models saved by notebooks 2 and 3.

## Running a notebook on Colab

1. Open the notebook in Colab: File → Open notebook → GitHub, and paste this repository's URL.
2. Pick the runtime in the table above (Runtime → Change runtime type).
3. Run the cells from the top. The first cells install packages, check the GPU and mount Drive.

Notebooks 2, 3 and 5 install what they need with `pip`.

Notebooks 1 and 4 clone this repository (`REPO_URL`, `COMMIT = "main"` in the settings cell),
install the `nerproj` package with `uv`, and start a vLLM server with Gemma 4 31B on an A100
40 GB (you may need to accept Gemma's licence on Hugging Face first). After a disconnect, run
the setup sections again; tagging resumes from its cache. Notebook 1 logs to Weights & Biases
offline; set `WANDB_ONLINE = True` and add a `WANDB_API_KEY` Colab secret to log online.

The code here is the final version: the prompt of the 2026-12-03 tagging run, plus the OntoNotes
label conventions and schema-constrained answers added on 2026-12-08. With Gemma's cached
answers it gives exactly the training data of rounds 1 and 2.

## Running locally

The `nerproj` package (Python 3.11):

```bash
pip install uv
uv sync                                   # creates .venv from uv.lock
export NERPROJ_DATA=/path/to/data         # the layout of MyDrive/nerproj/data above
export NERPROJ_OUT=/path/to/outputs
uv run nerproj-prepare prepare.sources=[dansk]      # raw DANSK -> processed/
uv run nerproj-tag tagger=gemma4                    # tag posts (needs a vLLM server, or Gemma's cached answers)
```

The commands take Hydra overrides; the settings they read are in `configs/`.

`6_span_adv_score.ipynb` (agreement and span scores) runs locally on CPU. It reads, relative to
`notebooks/`:

```
../Evaulatation/
├── nerproj_share/01_hand_labels/            annotator1_400.jsonl, annotator2_400.jsonl, annotator1_second_labels_on_50_annotator2_bsky_da.jsonl
├── nerproj_share/02_gemma_labels/           gemma_social_gold.jsonl (notebook 4's tagged social_gold)
├── nerproj_share/05_analysis_dev/           predictions_dev_*_s1.jsonl (notebook 5)
├── annotator2_overlap_annotations/          annotator2_da_overlap.jsonl, annotator2_en_overlap.jsonl
└── test_eval_results/                       predictions_test_*_s1.jsonl (notebook 5, section 8)
```
