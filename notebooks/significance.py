"""Paired bootstrap on the Czech test sets.

The seed runs in evaluation.py only measure training randomness. With ~51 Czech
test loans, the bigger uncertainty is *which words* ended up in the test set.
The bootstrap resamples the test words (with replacement, separately within each
Czech pair) many times and recomputes the metric, which gives

  - a 95% confidence interval for each model, and
  - for two models A and B evaluated on the *same* resamples, a 95% interval
    for the difference A - B and the share of resamples in which A is better.

The metric per resample is the mean over the two Czech pairs, as in the tables
of evaluate-czech-features.ipynb.

Per-word predictions are saved to Final_results/czech_features/predictions/
(also useful for error analysis); results go to Final_results/czech_features/bootstrap.csv.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

import evaluation as ev
import feature_pipeline as fp

PRED_DIR = ev.RESULTS_DIR / "predictions"
BOOT_FILE = ev.RESULTS_DIR / "bootstrap.csv"

# (name, A = (feature set, classifier), B = (feature set, classifier)); A is the "new" side
COMPARISONS = [
    ("new pipeline vs paper",          ("attn_shared+bgem3", "RF"),  ("paper", "RF")),
    ("BGE-M3 vs no semantics",         ("attn_shared+bgem3", "RF"),  ("attn_shared", "RF")),
    ("BGE-M3 vs old mBERT/XLM",        ("attn_shared+bgem3", "RF"),  ("attn_shared+old", "RF")),
    ("BGE-M3 vs GTE",                  ("attn_shared+bgem3", "RF"),  ("attn_shared+gte", "RF")),
    ("BGE-M3 vs mmBERT+GTE (current)", ("attn_shared+bgem3", "RF"),  ("attn_shared+mmbert_gte", "RF")),
    ("XGB vs RF",                      ("attn_shared+bgem3", "XGB"), ("attn_shared+bgem3", "RF")),
    ("RF vs LR (paper classifier)",    ("attn_shared+bgem3", "RF"),  ("attn_shared+bgem3", "LR")),
    ("new pipeline vs paper (NN)",     ("attn_shared+bgem3", "RF"),  ("paper", "NN")),
    ("RF vs NN",                       ("attn_shared+bgem3", "RF"),  ("attn_shared+bgem3", "NN")),
]

METRICS = {
    "ap": lambda y, s, p: average_precision_score(y, s),
    "f1": lambda y, s, p: f1_score(y, p, zero_division=0),
}


def predictions(setting: str, split: str, fs: str, clf: str, seed: int = 0) -> pd.DataFrame:
    """Per-word scores/predictions on the Czech test sets (cached on disk)."""
    path = PRED_DIR / f"{setting}__{split}__{fs}__{clf}__s{seed}.csv"
    if path.exists():
        return pd.read_csv(path)
    cols = ev.FEATURE_SETS[fs]
    test_pairs = fp.load_pairs("czech")
    groups = [test_pairs] if setting != "czech_only" else [[p] for p in test_pairs]
    out = []
    for group in groups:
        tr = pd.concat([ev.frame(p, split, "train") for p in ev.training_pairs(setting, group[0])])
        tests = [(p, ev.frame(p, split, "test")) for p in group]
        x_te = np.vstack([te[cols].values for _, te in tests])
        scores, preds = ev.fit_predict(clf, tr[cols].values, tr["label_bin"].values, x_te, seed)
        i = 0
        for p, te in tests:
            n = len(te)
            out.append(pd.DataFrame({
                "pair": p, "loan_word": te["loan_word"].values, "original_word": te["original_word"].values,
                "label": te["label"].values, "y": te["label_bin"].values,
                "score": scores[i:i + n], "pred": np.asarray(preds[i:i + n]).astype(int)}))
            i += n
    df = pd.concat(out, ignore_index=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def _score(df: pd.DataFrame, idx: dict[str, np.ndarray], metric: str) -> float:
    f = METRICS[metric]
    y, s, p = df["y"].values, df["score"].values, df["pred"].values
    return float(np.mean([f(y[i], s[i], p[i]) for i in idx.values()]))


def paired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, metric: str = "ap",
                     n_boot: int = 2000, seed: int = 0) -> dict:
    """Bootstrap the difference metric(a) - metric(b) on identical resamples."""
    if not ((a["pair"].values == b["pair"].values).all()
            and (a["loan_word"].astype(str).values == b["loan_word"].astype(str).values).all()):
        raise ValueError("prediction frames are not aligned on the same test rows")
    full = {p: np.where(a["pair"].values == p)[0] for p in a["pair"].unique()}
    rng = np.random.default_rng(seed)
    va, vb = np.empty(n_boot), np.empty(n_boot)
    for k in range(n_boot):
        idx = {p: rng.choice(ix, size=len(ix), replace=True) for p, ix in full.items()}
        va[k], vb[k] = _score(a, idx, metric), _score(b, idx, metric)
    d = va - vb
    ci = lambda v: np.percentile(v, [2.5, 97.5])
    sa, sb = _score(a, full, metric), _score(b, full, metric)
    return {"metric": metric,
            "a": sa, "a_lo": ci(va)[0], "a_hi": ci(va)[1],
            "b": sb, "b_lo": ci(vb)[0], "b_hi": ci(vb)[1],
            "diff": sa - sb, "diff_lo": ci(d)[0], "diff_hi": ci(d)[1],
            "p_a_better": float((d > 0).mean())}


def run(settings=("zero_shot", "retrained", "czech_only"), split="alldata",
        metrics=("ap", "f1"), n_boot=2000) -> pd.DataFrame:
    rows = []
    for setting in settings:
        for name, (fa, ca), (fb, cb) in COMPARISONS:
            t0 = time.time()
            a = predictions(setting, split, fa, ca)
            b = predictions(setting, split, fb, cb)
            for m in metrics:
                r = paired_bootstrap(a, b, m, n_boot)
                rows.append({"setting": setting, "split": split, "comparison": name,
                             "A": f"{fa} / {ca}", "B": f"{fb} / {cb}", **r})
            last = rows[-len(metrics)]
            print(f"{setting:10s} {name:32s} AP diff {last['diff']:+.3f} "
                  f"[{last['diff_lo']:+.3f}, {last['diff_hi']:+.3f}] P(A>B)={last['p_a_better']:.2f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(BOOT_FILE, index=False)
    return out


if __name__ == "__main__":
    run()
