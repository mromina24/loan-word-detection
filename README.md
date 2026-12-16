# Loanword detection on unseen language pairs

PA164 team project (Masaryk University). We reproduce
*A Generalized Method for Automated Multilingual Loanword Detection* (Nath et al., COLING 2022)
and extend it to three language pairs the model has never seen: **Czech–German, Czech–English
and Czech–French**.

Team: Kryštof Matuštik · Lara Carvalho · Mykyta Sypko · Romina Mihalič

## Quick start (for reviewers)

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python apply-epitran-extensions.py  # patched Czech IPA rules, needed only for the "full" mode
```

Then open **[`notebooks/run_pipeline.ipynb`](notebooks/run_pipeline.ipynb)**, choose a mode in its
second cell and run all cells:

| `MODE` | what it does | time |
|---|---|---|
| `"results"` (default) | loads the saved results and shows every number from the presentation | < 1 min |
| `"verify"` | retrains the main Random Forest models from the feature files in the repo and checks they give exactly the saved numbers | ~5 min, CPU |
| `"full"` | rebuilds the Czech pipeline from scratch (datasets → splits → features → all evaluations) | ~4 h, GPU recommended |

The notebook is committed with the output of the `"results"` mode, so the numbers can be read on
GitHub without running anything. `"results"` and `"verify"` need no GPU and no internet: all feature
files and results are in the repository. Tested from a fresh clone with Python 3.12 and 3.14 on Windows.

**Standalone use** (e.g. Google Colab, or only the `.ipynb` file downloaded): the notebook's
first code cell notices it is not inside the repository, downloads the tagged release
(`https://github.com/mromina24/loan-word-detection/archive/refs/tags/v2.2.zip`, ~100 MB) next to
itself and installs missing packages. No other setup is needed.

## Task

A word pair (a Czech word, a candidate donor word) is classified as **loan** or **not loan**.
A loan sounds similar **and** means the same. Negatives are synonyms (same meaning, different form),
hard negatives (similar sound, different meaning) and random pairs. The candidate pair is given; the
model does not search for the donor word itself (same task setup as the paper).

## Pipeline

```
Wiktionary ──► word pairs ──► IPA (Epitran / eng_to_ipa) ──► 9 features per pair ──► classifier
             loans, synonyms,                                 │
             hard negatives,                                  ├─ 7 edit distances (PanPhon + Levenshtein)
             randoms                                          ├─ shared cross-attention model → 1 logit
                                                              └─ BGE-M3 cosine similarity
```

**Features of the final model** (`attn_shared+bgem3`, defined in `notebooks/evaluation.py`):

| # | feature | meaning |
|---|---|---|
| 1–6 | PanPhon distances on IPA (Fast Levenshtein, Dolgo Prime, Feature Edit, Hamming, Weighted, Partial Hamming), divided by max length | do the words **sound** alike? |
| 7 | plain Levenshtein on spelling | do they **look** alike? |
| 8 | `DNN_logits_shared` | one cross-attention model over PanPhon phoneme vectors, trained on the 12 original pairs only |
| 9 | `cos_bgem3` | BGE-M3 cosine similarity: do they **mean** the same? |

**What we changed compared to the paper**

| | paper | ours |
|---|---|---|
| phonetic network | separate MLP **per language pair** on flattened PanPhon vectors (`dnn_old`) | **one** cross-attention model shared by all pairs (`notebooks/feature_pipeline.py`, `AttentionPairModel`) |
| semantic similarity | mBERT + XLM-100 | BGE-M3 (best of mmBERT, GTE, XLM-R, BGE-M3) |
| Czech IPA | stock Epitran (wrong voicing, ř, ě) | patched rules in `epitran-extensions/` ([czech-epitran-setup.md](czech-epitran-setup.md)) |
| classifiers | LR, SVM, RF, NN | the same + XGBoost; paired bootstrap CIs; 5 seeds |

## Results

**Reproduction** (12 original pairs, `alldata`, NN, loan class):

| | Precision | Recall | F1 |
|---|---|---|---|
| paper, Table 3 | 0.83 | 0.75 | 0.79 |
| our rerun | 0.83 | 0.74 | 0.78 |

**Unseen Czech pairs** (trained on the 12 original pairs only, `alldata`, Random Forest, mean over
3 pairs and 5 seeds):

| features | Precision | Recall | F1 | AP |
|---|---|---|---|---|
| paper's features | 0.60 | 0.38 | 0.46 | 0.64 |
| 7 edit distances only | 0.71 | 0.79 | 0.75 | 0.79 |
| **ours** (shared attention + BGE-M3) | **0.83** | **0.82** | **0.82** | **0.88** |

* With the paper's own NN classifier: F1 0.38 → 0.81. XGBoost, LR and SVM give the same picture.
* Paired bootstrap (2000 resamples): ours vs paper's features, F1 +0.36, 95% CI [0.25, 0.50].
* **Why the paper's method fails:** its per-pair network gives each pair its own score scale.
  Loans of the training pairs average +3.4, non-loans −11.2, but Czech loans −5.6, so they look
  like non-loans. Dropping that one feature already gives F1 0.75; our features add ~0.07 F1 /
  0.09 AP on top.

Details: [RESULTS_VS_PAPER.md](RESULTS_VS_PAPER.md) (comparison with the paper's tables),
[PROJECT_LOG.md](PROJECT_LOG.md) (what changed at each step, problems and fixes).

**Limitations:** small Czech test sets (65 test loans in total; CIs about ±0.07 AP); the candidate
donor word is given; BGE-M3 was chosen by comparing encoders on the Czech results (GTE is equally
good); only one new target language.

## Repository layout

```
notebooks/
  run_pipeline.ipynb        ← start here: whole pipeline / results / verification
  run_czech_pipeline.py     same Czech pipeline as a script (resumable: --from N)
  feature_pipeline.py       attention models (per-pair + shared) and semantic encoders
  evaluation.py             feature sets × classifiers × settings × splits → results.csv
  significance.py           paired bootstrap CIs
  clean_eval.py, error_analysis.py   noisy-row check and error analysis
  scraper.ipynb, scraper-lemmas.ipynb            1. scrape loans / lemmas from Wiktionary
  make-datasets(-czech).ipynb                    2. loans, synonyms, hard negatives, randoms
  remove-overlaps.ipynb                          3. remove overlapping negatives
  make-train-test-splits(-czech).ipynb           4. balanced / realdist / alldata, 90:10
  get_logits_cos_sims(-czech).ipynb              5. paper's features (per-pair MLP, mBERT, XLM)
  evaluate-experiments.ipynb                     6. paper's classifiers on the 12 original pairs
Datasets/
  Loans, Synonyms, Hard-Negatives, Randoms/      one CSV per pair and kind
  production_train_test/, train_test_split/      splits with the paper's features
  features/                                      splits with all features (input of evaluation.py)
Final_results/
  all_data/, real_dist/, balanced/               reproduction of the paper (12 pairs)
  czech_features/                                Czech results: results.csv, bootstrap.csv, predictions/
models/attention_shared.pt, torch_models/        trained attention models
epitran-extensions/, apply-epitran-extensions.py patched Czech G2P rules
language-pairs.json, language-pairs-czech.json   which pairs are used
```

## Reproducing everything from scratch

1. **Czech pipeline:** `MODE = "full"` in `notebooks/run_pipeline.ipynb`, or from `notebooks/`:
   `python run_czech_pipeline.py` (`--list` prints the steps, `--from N` resumes after an error).
   It starts from the scraped files in `notebooks/results/` and moves the current Czech results to
   `_backup/<date>/` before overwriting them.
2. **Scraping** (optional, needs internet; Wiktionary changes over time, so new scrapes differ
   slightly): run `scraper.ipynb` and `scraper-lemmas.ipynb` for the pairs in `language-pairs*.json`.
3. **Original 12 pairs** (reproduction of the paper): `make-datasets.ipynb` →
   `remove-overlaps.ipynb` → `make-train-test-splits.ipynb` → `get_logits_cos_sims.ipynb`
   (or `get_logits_cos_sims_colab.ipynb` on Colab) → `evaluate-experiments.ipynb`.

Set UTF-8 mode before running notebooks on Windows: `$env:PYTHONUTF8=1` (PowerShell).

## Team contributions

| | role | contribution |
|---|---|---|
| Romina Mihalič | repository & presentation | set up the GitHub repository, reran the paper's pipeline on the 12 pairs, created the presentation |
| Lara Carvalho | Czech data | scraped the three Czech pairs; fixed 89 wrong source words and the English IPA; rebuilt the splits |
| Kryštof Matuštik | phonetics | Czech Epitran rules; replaced the paper's per-pair MLP with one cross-attention model shared by all pairs |
| Mykyta Sypko | semantics & evaluation | modern semantic encoders (BGE-M3), 5 classifiers, seeds, bootstrap CIs, error analysis; found the broken per-pair feature |

Original code: [csu-signal/loan-word-detection](https://github.com/csu-signal/loan-word-detection).
