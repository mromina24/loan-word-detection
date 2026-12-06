# Project log: what we changed, why, and what it did

This file tells the story of the project in order: for each stage, what was wrong,
what we changed, and how the numbers moved. Commit hashes point to the code.

All Czech numbers below are **average precision (AP)**, Random Forest, `alldata` split,
**zero-shot** setting (train on the 12 original pairs, test on Czech, the analogue of
the paper's holdout pairs), unless stated otherwise. Raw numbers live in
`Final_results/czech_features/results.csv`; confidence intervals in `bootstrap.csv`.

## Final result (TL;DR)

| features | Czech-English | Czech-German | Czech-French | mean AP | mean F1 |
|---|---|---|---|---|---|
| paper (phonetic distances + old MLP + mBERT/XLM) | 0.774 | 0.577 | 0.564 | 0.638 | 0.459 |
| + shared attention model instead of old MLP | 0.924 | 0.745 | 0.850 | 0.840 | 0.744 |
| + BGE-M3 instead of mBERT/XLM (**our pipeline**) | **0.938** | **0.787** | **0.914** | **0.880** | **0.823** |

Paired bootstrap, 2000 resamples of the Czech test words, 95% CI, zero-shot:

- Our pipeline vs. paper's features (both with RF): **+0.24 AP [+0.15, +0.32]**
- Our pipeline (RF) vs. the paper's actual final setup (paper features + NN): **+0.38 AP [+0.27, +0.48]**
- BGE-M3 vs. old mBERT/XLM (same attention features): +0.04 AP [+0.01, +0.08], significant
- Classifier choice (RF vs. LR / SVM / XGB / NN) with our features: no significant difference

---

## Stage 0: Reproducing the paper (`a171d2a`, 2026-11-22)

- Original code from csu-signal, rerun on the 12 original pairs; notebooks made Colab-friendly.
- Paper pipeline: 7 phonetic distance features (Levenshtein, Dolgopolsky, PanPhon feature
  distances) + logit of an MLP over flattened PanPhon vectors + cosine similarity of
  mBERT and XLM-100 embeddings, then LR / SVM / RF / NN classifiers.

## Stage 1: Czech IPA with Epitran (`01f82ac`)

- **Problem:** stock Epitran's Czech G2P is wrong in systematic ways: word-initial
  stops get voiced (`třešeň → dreʃeɲ`), `ř` becomes plain `r`, no final devoicing.
  Bad IPA directly corrupts every phonetic feature.
- **Change:** patched rules in `epitran-extensions/` + `apply-epitran-extensions.py`.
- Details: [`czech-epitran-setup.md`](czech-epitran-setup.md).

## Stage 2: Attention model instead of the old MLP (`8e99afb`)

- **Problem:** the paper's MLP sees zero-padded, flattened PanPhon vectors and is trained
  with lr 1e-5 for 5000 full-batch epochs. On Romanian-Hungarian it reaches train F1 0.11:
  it never learned the task, and its logit adds nothing to the distance features.
- **Change:** a cross-attention model over phoneme sequences (loan ↔ source),
  mini-batch training with early stopping. Attention weights are a learned phoneme alignment.
- **Effect (Romanian-Hungarian, final RF F1):** 0.488 → 0.754.
- Details: [`sequence-attention-improvement.md`](sequence-attention-improvement.md).

## Stage 3: Czech datasets (`3177797`, `671f8b6`, `d0f49dd`, `2254055`)

- Czech-English and Czech-German loans, hard negatives, synonyms and random pairs, built
  in the same format as the original data, regenerated with the patched Epitran.
- Train/test overlaps removed.

## Stage 4: Modern semantic encoders (`4c7da9d`, `80da2fc`, `ce65076`)

- **Problem:** mBERT and XLM-100 are 2019-era models; cosine similarity of their
  embeddings is a weak meaning signal, especially for short words.
- **Change:** `notebooks/feature_pipeline.py` computes similarities with mmBERT, GTE,
  XLM-R and BGE-M3; `notebooks/evaluation.py` evaluates every feature set × classifier
  (LR, SVM, RF, XGBoost) × setting (zero_shot / retrained / czech_only).
- **Result:** BGE-M3 is the best single encoder (current data, with shared attention:
  BGE-M3 0.880, mmBERT+GTE 0.860, GTE 0.859, old mBERT/XLM 0.840, XLM-R 0.832).
  Adding GTE on top of BGE-M3 does not help (0.875).

## Stage 5: One shared attention model for all pairs (`e49b5cd`, `9f170b5`, `f6a9d04`)

- **Problem:** the attention model was trained separately per language pair, so each
  pair's logits live on a different scale. Czech loans got much lower logits than loans
  of the original pairs, so a classifier trained on the 12 original pairs misread them.
  Z-scoring the logits per pair (`attn_z*` feature sets) did not fix it: it made results worse.
- **Change:** a single attention model trained on all pairs, so logits share one scale
  (`DNN_logits_shared`, feature sets `attn_shared*`).
- **Effect (current data, + BGE-M3):** per-pair 0.838 mean AP → shared 0.880; the biggest gain
  is on Czech-French (0.804 → 0.914).

## Stage 6: Statistics (`7665e8d`)

- **Problem:** the Czech test sets are tiny (now 21 / 29 / 15 loans for CE / CG / CF),
  so a difference of 0.02 AP can be noise.
- **Change:** `notebooks/significance.py`: paired bootstrap over test words (CIs for each
  model and for differences); 5 training seeds.
- **Finding:** seed std is about 0.002, so test-set sampling, not training randomness,
  dominates the uncertainty. Model CIs are about ±0.07.

## Stage 7: Error analysis and data fixes (`08f215c`, `1880c1d`, `1c7e363`, `a057d15`, `7551d2e`, `f666ae6`, `8095bdf`, `13900d3`)

Error analysis (`errors_best_model.csv`, `error_rates.csv`) showed many errors came from the
data, not the model:

- **English IPA:** `eng_to_ipa` marks words it does not know with `*` and leaves them
  unconverted, so phonetic features were computed on spelling. Fixed (`08f215c`), then data
  and features regenerated (`a057d15`).
- **Wrong source words:** e.g. Czech `anoda` linked to English *another* instead of *anode*.
  Lara reviewed the loans: 89 fixed, 8 dropped (`notebooks/results/czech_source_fixes.csv`).
- Datasets regenerated, overlaps removed, splits redone (`13900d3`).
- `notebooks/clean_eval.py` measured what the remaining noisy rows (reconstructed proto-forms,
  failed IPA, identical-word non-loans) cost: dropping them from the test set raises our AP
  0.880 → 0.932 and the paper's 0.638 → 0.702, while dropping the same number of random rows
  changes nothing.
- Pre-fix results are kept in `Final_results/czech_features_before_ipa_fix/` (CE 0.804, CG 0.725
  for attn_shared+bgem3). **Data changed between runs, so before/after is not a controlled comparison.**

What the model gets wrong, share of Czech test rows misclassified (zero-shot, RF, from `error_rates.csv`):

| row type | n | paper | attn + old | attn, no semantics | attn + BGE-M3 |
|---|---|---|---|---|---|
| loans (missed) | 65 | 63% | 32% | 29% | **20%** |
| hard negatives (false alarm) | 216 | 6.5% | 2.8% | 3.2% | **1.9%** |

## Stage 8: Czech-French and one-command pipeline (`f1f442b`, `e762491`, `80026d9`)

- **Czech-French** added (Lara): our own new language pair. Its purpose is a new dataset and
  another unseen-language test, not improving the model. Adding it to training changed CE/CG
  results by at most 0.004 AP.
- `notebooks/run_czech_pipeline.py` regenerates everything (IPA, splits, logits, similarities,
  evaluation, bootstrap) for the pairs in `language-pairs-czech.json`. Full rerun: about 4 hours.
- Released as tag **v2.0**.

## Stage 9: The paper's NN classifier (`d63cd92`)

- **Problem:** the paper's final model is a 512-256-128 MLP (NN), and the paper evaluates
  unseen pairs only with it. Our evaluation had LR / SVM / RF / XGB but not NN.
- **Change:** NN run with the paper's settings (Adam, lr 1e-5, 5000 full-batch epochs) on
  paper, attn+old and attn+bgem3 features.
- **Result (zero-shot mean AP):** paper+NN 0.497, attn+old+NN 0.808, attn+bgem3+NN 0.870.
  With our features every classifier lands at 0.87–0.88; with the paper's features linear
  models drop to ~0.31. The improvement comes from the features, not the classifier.
- Released as tag **v2.1**.

## Mean AP by classifier (all three settings)

| setting | features | LR | SVM | RF | NN | XGB |
|---|---|---|---|---|---|---|
| zero_shot | paper | .322 | .307 | .638 | .497 | .652 |
| zero_shot | attn + old | .814 | .821 | .840 | .808 | .820 |
| zero_shot | attn + BGE-M3 | .866 | .867 | .880 | .870 | .874 |
| retrained | paper | .328 | .311 | .648 | .499 | .631 |
| retrained | attn + old | .822 | .829 | .845 | .821 | .849 |
| retrained | attn + BGE-M3 | .873 | .874 | .882 | .876 | .903 |
| czech_only | paper | .557 | .547 | .654 | .184* | .621 |
| czech_only | attn + old | .873 | .879 | .820 | .842 | .815 |
| czech_only | attn + BGE-M3 | .899 | .899 | .880 | .914 | .877 |

`attn` = shared attention model. \* Not a real result: with only one small Czech pair, the NN
with the paper's lr 1e-5 does not train. Do not use the czech_only "paper (NN)" comparison
(+0.70) in the presentation.

## Known limitations

- **Small test sets:** 65 Czech test loans in total; CIs are about ±0.07 per model.
- **Phonetic distances alone are strong on Czech-English** (AP 0.953 with no logit and no
  semantics): English loans in Czech are often near-identical in form. Gains from the attention
  model and BGE-M3 show up mainly on Czech-German and Czech-French.
- **Before/after the data fixes is not controlled:** data, splits and models all changed.
- **Gold labels still have some noise:** reconstructed proto-forms and a few unverified sources remain.
