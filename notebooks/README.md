# Notebooks, by project phase

All of them run on Google Colab (GPU). Data and results live on Google Drive, never in the repo.

| Phase | Notebook | When | What it did | Output on Drive |
|---|---|---|---|---|
| 0 | `0_data_preparation.ipynb` | 2026-12-08 to 12-16 | Record of how the data for phases 2–3 was built: label-convention rebuild of DANSK and the LLM-tagged posts (`nerproj-prepare`, `nerproj-tag` from cache), DaN+ Reddit dev/test rebuilt with `tools/fetch_danplus_reddit.py`, upload to Drive; DaN+ news/Twitter/Arto are downloaded by notebook 2. | `MyDrive/gliner_dansk/data/` |
| 1 | `1_llm_tagging_colab.ipynb` | 2026-12-03 | Sampled Reddit/Bluesky posts and tagged them with Gemma 4 31B (vLLM, A100 40 GB, FP8). | `MyDrive/nerproj/data/` (tagged posts, LLM answer cache) |
| 2 | `2_round1_sources.ipynb` | 2026-12-16 | Round 1: GLiNER (`urchade/gliner_multi-v2.1`) fine-tuned on each Danish source alone (LLM-tagged Reddit, LLM-tagged Bluesky, DANSK, DaN+ news) and all four mixed; 80k tokens per source, seed 1 (Reddit also seeds 2 and 3); evaluated on DaN+ (news, Twitter, Arto, Reddit) with person/location/organization/miscellaneous. | `MyDrive/gliner_dansk/results_danplus/` |
| 3 | `3_round2_staged_training.ipynb` | 2026-12-17 | Round 2: staged training instead of mixing (gold → silver, with and without replay; annealed mix; silver → gold, with and without replay; gold → gold as a control); same data and evaluation as round 1; 1 seed first. | `MyDrive/gliner_dansk/results_round2/`; best model over both rounds in `results_danplus/best_model/` |
| 4 | `4_gemma_vs_hand_labels_colab.ipynb` | 2026-12-17 | Gemma 4 31B (same setup as phase 1) tags the hand-labelled posts (`social_gold`, 400 by annotator 1 + 400 by annotator 2; the report uses the 400 Danish posts) and is scored against them: 18 OntoNotes labels and the 4 labels of phases 2–3, per language and source. Shows how good the LLM training labels are. | `MyDrive/nerproj/data/tagged/ontonotes18/gemma4_31b_v1/social_gold/` |
| 5 | `5_error_analysis.ipynb` | 2026-12-17 | Error analysis on DaN+ dev of the saved models (gold only, silver only, D, G): P/R/F1 per domain and label, paired bootstrap between models, error types and confusions, convention mismatches (`-deriv`/`-part`), recall by entity form, examples and a CSV of all errors. Section 8: the final test on DaN+ test, run once (2026-12-18) on three models fixed on dev beforehand: gold only, silver only, D. | `MyDrive/gliner_dansk/results_analysis/` |

Phases 2 and 3 share their data and label scheme: training files on Drive in
`MyDrive/gliner_dansk/data/` (`reddit_da_train.jsonl`, `bsky_da_train.jsonl`, `dansk_train.jsonl`,
`da_reddit_dev.tsv`, `da_reddit_test.tsv`); DaN+ news/Twitter/Arto are downloaded by the
notebooks (pinned commit).

## Where the training and evaluation data came from

No single notebook built it; four steps did (details and commands in `0_data_preparation.ipynb`):

| Data | Made by | When |
|---|---|---|
| DANSK, Reddit, Bluesky (first version) | `1_llm_tagging_colab.ipynb` on Colab: `nerproj-prepare` and Gemma tagging (`nerproj-tag`), saved to `MyDrive/nerproj/data/` | 2026-12-03 |
| DANSK, Reddit, Bluesky (**the version used**) | Terminal: the same two commands rerun with the OntoNotes conventions, from Gemma's cached answers | 2026-12-08 |
| DaN+ Reddit dev/test | `tools/fetch_danplus_reddit.py`, from a Pushshift dump | 2026-12-16 |
| Upload to `MyDrive/gliner_dansk/data/` | By hand (file names in notebook 0) | 2026-12-16 |
| DaN+ news, Twitter, Arto | `2_round1_sources.ipynb` downloads them into `MyDrive/gliner_dansk/data/danplus/` at its first run (pinned commit) | 2026-12-16 |
