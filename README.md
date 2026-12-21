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
| 4 | `4_gemma_vs_hand_labels_colab.ipynb` | Gemma tags the 800 hand-labelled posts and is scored against them | Colab A100 40 GB |
| 5 | `5_error_analysis.ipynb` | Error analysis on DaN+ dev; section 8 is the final, one-time run on DaN+ test | Colab CPU or GPU |
| – | `span_adv_score.ipynb` | Annotator agreement (Cohen's kappa, span F1) and span-level scores of the final models | Local, CPU |

## Data

**No data is in this repository.** The notebooks read it from Google Drive.

| Data | How to get it |
|---|---|
| DANSK | `uv run python tools/fetch_dansk.py` (Hugging Face `chcaa/dansk-ner`, pinned revision, CC BY-SA 4.0) |
| DaN+ news, Twitter, Arto | Downloaded by notebook 2 on its first run (pinned commit of `bplank/DaNplus`) |
| DaN+ Reddit dev/test | DaN+ ships these labels without text. `tools/fetch_danplus_reddit.py` rebuilds them from a Pushshift dump of r/Denmark; usage is at the top of the script |
| Reddit/Bluesky posts, Gemma's labels, our 800 hand-labelled posts | **Not public.** They contain posts by real users (GDPR). Notebook 1 shows how to sample and tag your own |

The training notebooks (2, 3, 5) expect these files in `MyDrive/gliner_dansk/data/`:

```
reddit_da_train.jsonl   bsky_da_train.jsonl   dansk_train.jsonl   # training data, OntoNotes labels
da_reddit_dev.tsv       da_reddit_test.tsv                          # DaN+ Reddit, rebuilt
danplus/                                                            # created by notebook 2
```

Notebook 0 shows how each file was made. Notebooks 1 and 4 use `MyDrive/nerproj/` instead.

## Running a notebook on Colab

1. Open the notebook in Colab: File → Open notebook → GitHub, and paste this repository's URL.
2. Pick the runtime in the table above (Runtime → Change runtime type).
3. Run the cells from the top. The first cells install packages, check the GPU and mount Drive.
   If your data is somewhere other than the paths above, change `ROOT` (notebooks 2, 3, 5) or
   `DRIVE_ROOT` (notebooks 1, 4) in the settings cell.

Notebooks 2, 3 and 5 install what they need with `pip` and need nothing else from this
repository.

Notebooks 1 and 4 run the `nerproj` package in this repository and start a vLLM server with
Gemma 4 31B (you may need to accept Gemma's licence on Hugging Face first). As run for the project, they
took the code from the group's private course repository at a fixed commit. To run them from
this repository instead:

- **Notebook 1:** in the settings cell, set `REPO_URL` to this repository's URL,
  `COMMIT = "main"` and `PROJECT_DIR = "/content/repo"`. In the clone cell, use `REPO_URL`
  instead of `CLONE_URL`, since this repository is public and needs no token. Set
  `WANDB_ONLINE = False` unless you have a Weights & Biases key in Colab secrets.
- **Notebook 4:** replace the unzip cell with
  `!git clone -q <this repository's URL> /content/project/exam_project`, then run the rest.

The code here is the final version, with the OntoNotes label conventions added on 2026-12-08.
Tagging with it gives the labels used in rounds 1 and 2, not the first version from notebook 1's
run on 2026-12-03.

## Running the package locally

```bash
pip install uv
uv sync                                   # creates .venv from uv.lock
export NERPROJ_DATA=/path/to/data         # raw/, processed/, tagged/, cache/
export NERPROJ_OUT=/path/to/outputs
uv run nerproj-prepare prepare.sources=[dansk]      # raw DANSK -> unified JSONL
uv run nerproj-tag tagger=gemma4                    # tag posts (needs a vLLM server or Gemma's cached answers)
```

The commands take Hydra overrides; the settings they read are in `configs/`.

`span_adv_score.ipynb` runs locally. It reads the hand labels, Gemma's labels and the
prediction files of notebook 5 from a folder `../Evaulatation/` next to `notebooks/`; set the
paths in its first cells.
