# Our results vs. the paper (Nath et al., COLING 2022)

**Short answer:** on language pairs the model has never seen, the paper's method gets
**F1 ≈ 0.4**, both on its own holdout pairs and on our Czech pairs. Our pipeline gets
**F1 0.82** on the Czech pairs. That is higher than the paper's own result on the 12 pairs
it was *trained* on (F1 0.79). The main gain is **recall**: 0.31 → 0.82.

All numbers are for the **loan class** (precision, recall, F1 of "is a loanword"), the
paper's primary metrics. Main distribution is **alldata** (all collected data, few loans
per pair: the hardest setting, and the one the paper uses for unseen pairs).

## 1. Main comparison (alldata, unseen language pairs)

| | test data | Precision | Recall | F1 |
|---|---|---|---|---|
| Paper, pairs it was trained on (Table 3, "all") | 12 original pairs | 0.83 | 0.75 | 0.79 |
| Paper, unseen pairs (Table 4, mean of 4 pairs) | fa-ar, hu-de, de-it, ca-ar | 0.57 | 0.33 | 0.41 |
| Paper's method (features + NN), rerun by us | 3 Czech pairs (unseen) | 0.51 | 0.31 | 0.38 |
| **Our pipeline** (attention model + BGE-M3, RF) | 3 Czech pairs (unseen) | **0.84** | **0.82** | **0.82** |

How to read it:

- Rows 2 and 3 agree: the paper's method behaves the same on our Czech pairs as on its own
  unseen pairs (F1 0.38 vs 0.41). So our Czech data is a fair test, not an unusually hard one.
- Rows 3 and 4 are the **clean comparison**: same data, same split, same test words, only the
  method differs. F1 0.38 → 0.82.
- Our rerun of the paper's code on the 12 original pairs gives P 0.83 / R 0.74 / F1 0.78,
  matching the paper's Table 3 (0.83 / 0.75 / 0.79). Our reproduction is faithful.

## 2. Per Czech pair (alldata, zero-shot)

| pair | test loans | loan share | Paper P / R / F1 | **Ours P / R / F1** |
|---|---|---|---|---|
| Czech-German | 29 | 3.5% | 0.55 / 0.21 / 0.30 | **0.85 / 0.76 / 0.80** |
| Czech-English | 21 | 2.6% | 0.39 / 0.33 / 0.36 | **0.89 / 0.76 / 0.82** |
| Czech-French | 15 | 2.0% | 0.60 / 0.40 / 0.48 | **0.78 / 0.93 / 0.85** |
| **mean** | | | 0.51 / 0.31 / 0.38 | **0.84 / 0.82 / 0.82** |

For comparison, the paper's unseen pairs have loan shares of 1.3–11% and per-pair F1 of
0.14–0.69 (Table 4, Table 12).

## 3. Is the difference real? (paired bootstrap, 2000 resamples of the test words)

| comparison (zero-shot, alldata) | F1 difference | 95% CI |
|---|---|---|
| Ours vs. paper's method (features + NN) | **+0.44** | [+0.32, +0.58] |
| Ours vs. paper's features + Random Forest | **+0.36** | [+0.25, +0.50] |

Both intervals are far from zero, so the improvement is not luck from the small test sets.

## 4. Other distributions (Czech, zero-shot, Random Forest)

The paper also reports *realdist* (~10% loans) and *balanced* (50% loans).

| distribution | Paper features P / R / F1 | **Ours P / R / F1** |
|---|---|---|
| alldata (2–3.5% loans) | 0.60 / 0.39 / 0.46 | **0.84 / 0.82 / 0.82** |
| realdist (~10% loans) | 0.77 / 0.53 / 0.62 | **0.85 / 0.90 / 0.87** |
| balanced (50% loans) | 0.97 / 0.97 / 0.97 | 0.96 / 0.94 / 0.95 |

On balanced data both methods are near-perfect. The paper says the same (Appendix A.4):
with half the pairs being loans, almost any classifier is enough. The difference appears
where loans are rare, which is the realistic case.

## 5. Why ours is better (one line each)

1. **Alignment network → attention model.** The paper's MLP over flattened phoneme vectors
   barely learns (train F1 0.11 on Romanian-Hungarian). Our cross-attention model aligns
   phonemes and gives a much stronger signal. The paper itself suggests this in Sec. 7.1:
   "incorporating multi-head attention into the phonemic alignment network".
2. **One shared model for all pairs**, so its scores are comparable across languages.
   This matters most for unseen pairs.
3. **BGE-M3 instead of mBERT/XLM** for meaning similarity: +0.04 AP, significant.
   The paper found its semantic features had little influence (Sec. 7.2).
4. **Fixed Czech IPA and cleaned data:** wrong source words fixed, English IPA fixed.

## Caveats (say these if asked)

- **Small test sets:** 65 Czech test loans in total. The paper notes the same issue for its
  unseen pairs (Catalan-Arabic has 10 test loans). Means and CIs are reliable; single-pair
  numbers are approximate.
- **Rows 1–2 of table 1 are the paper's own data; rows 3–4 are Czech.** Comparing across
  datasets is indicative only. The strict comparison is rows 3 vs 4.
- **Classifier threshold:** P/R/F1 use the default 0.5 threshold, as in the paper. AP, which does
  not depend on a threshold, tells the same story: 0.50 → 0.88.

**Suggested slide line:** *"On unseen language pairs the original method finds 31% of the
loanwords (F1 0.38); ours finds 82% (F1 0.82), better than the original method on the
languages it was trained on."*

Sources: paper Tables 3, 4 and 12, Appendix A.4; our `Final_results/czech_features/results.csv`
and `bootstrap.csv`; reproduction in `Final_results/all_data/NN_results/final_results.csv`.
