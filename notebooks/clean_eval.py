"""How much would cleaning the Czech data help?

A row is "noisy" if
  - its source has no real pronunciation: reconstructed proto-form ("*fintô") or
    failed English IPA ("cybernetics*", eng-to-ipa marks unknown words with "*"), or
  - it is a non-loan whose two sides are the same word ("Languid - Languid").

Scenarios (RF, alldata split, seed 0, metric = mean over the two Czech pairs):
  full          - current numbers, all test rows
  clean_test    - same models, noisy test rows dropped
  control       - same models, the same number of *random clean* rows dropped
                  (per label, averaged over draws) -> shows the effect is not
                  just "smaller test set"
  clean_both    - noisy rows dropped from the Czech training rows too and the
                  model retrained (retrained / czech_only settings only; the
                  zero-shot model never sees Czech data), evaluated on clean test

Output: Final_results/czech_features/clean_eval.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

import evaluation as ev
import significance as sg

CZ = ["Czech-German", "Czech-English"]  # same order as the saved predictions
FEATURES = ["paper", "attn_shared", "attn_shared+old", "attn_shared+gte", "attn_shared+bgem3"]
RETRAIN_FEATURES = ["paper", "attn_shared+bgem3"]
CLF, SPLIT = "RF", "alldata"
OUT_FILE = ev.RESULTS_DIR / "clean_eval.csv"


def noisy(df: pd.DataFrame) -> pd.Series:
    s = lambda c: df[c].astype(str)
    no_ipa = (s("original_word").str.startswith("*") | s("original_word_epitran").str.endswith("*")
              | s("loan_word_epitran").str.endswith("*"))
    same_word = (df["label"] != "loan") & (s("loan_word").str.lower() == s("original_word").str.lower())
    return no_ipa | same_word


def _metrics(y, score, pred) -> dict:
    return {"ap": average_precision_score(y, score), "f1": f1_score(y, pred, zero_division=0)}


def _per_pair(pred: pd.DataFrame, keep: np.ndarray) -> dict[str, dict]:
    out = {}
    for p in CZ:
        m = (pred["pair"].values == p) & keep
        out[p] = _metrics(pred["y"].values[m], pred["score"].values[m], pred["pred"].values[m])
    return out


def _rows(scenario, setting, fs, per_pair) -> list[dict]:
    rows = []
    for metric in ("ap", "f1"):
        vals = {p: per_pair[p][metric] for p in CZ}
        vals["mean"] = float(np.mean(list(vals.values())))
        rows += [{"scenario": scenario, "setting": setting, "features": fs, "pair": p,
                  "metric": metric, "value": v} for p, v in vals.items()]
    return rows


def _control_keep(test: pd.DataFrame, bad: np.ndarray, rng) -> np.ndarray:
    """Drop as many random clean rows (per pair and label) as there are noisy ones."""
    keep = np.ones(len(test), bool)
    for _, g in test.groupby(["pair", "label"]):
        n_bad = int(bad[g.index].sum())
        clean_idx = g.index[~bad[g.index]]
        if n_bad:
            keep[rng.choice(clean_idx, size=min(n_bad, len(clean_idx)), replace=False)] = False
    return keep


def run(n_control: int = 200) -> pd.DataFrame:
    test = pd.concat([ev.frame(p, SPLIT, "test").assign(pair=p) for p in CZ], ignore_index=True)
    bad = noisy(test).values
    rows = []
    for setting in ev.SETTINGS:
        for fs in FEATURES:
            pred = sg.predictions(setting, SPLIT, fs, CLF)
            assert (pred["loan_word"].astype(str).values == test["loan_word"].astype(str).values).all()
            rows += _rows("full", setting, fs, _per_pair(pred, np.ones(len(test), bool)))
            rows += _rows("clean_test", setting, fs, _per_pair(pred, ~bad))
            rng = np.random.default_rng(0)
            draws = [_per_pair(pred, _control_keep(test, bad, rng)) for _ in range(n_control)]
            avg = {p: {m: float(np.mean([d[p][m] for d in draws])) for m in ("ap", "f1")} for p in CZ}
            rows += _rows("control", setting, fs, avg)

    # retrain without noisy Czech training rows
    for setting in ("retrained", "czech_only"):
        for fs in RETRAIN_FEATURES:
            cols = ev.FEATURE_SETS[fs]
            groups = [CZ] if setting == "retrained" else [[p] for p in CZ]
            per_pair = {}
            for group in groups:
                trs = []
                for p in ev.training_pairs(setting, group[0]):
                    d = ev.frame(p, SPLIT, "train")
                    trs.append(d[~noisy(d)] if p in CZ else d)
                tr = pd.concat(trs)
                te = test[test["pair"].isin(group) & ~bad]
                scores, preds = ev.fit_predict(CLF, tr[cols].values, tr["label_bin"].values, te[cols].values, 0)
                for p in group:
                    m = (te["pair"] == p).values
                    per_pair[p] = _metrics(te["label_bin"].values[m], scores[m], np.asarray(preds)[m])
            rows += _rows("clean_both", setting, fs, per_pair)
            print(f"retrained without noisy rows: {setting} {fs}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUT_FILE, index=False)
    return out


def table(df: pd.DataFrame, metric: str = "ap", pair: str = "mean") -> pd.DataFrame:
    t = df[(df.metric == metric) & (df.pair == pair)].pivot_table(
        index=["setting", "features"], columns="scenario", values="value")
    t = t[[c for c in ["full", "control", "clean_test", "clean_both"] if c in t.columns]]
    return t.reindex(ev.SETTINGS, level=0)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    test = pd.concat([ev.frame(p, SPLIT, "test").assign(pair=p) for p in CZ], ignore_index=True)
    print("noisy test rows:", test[noisy(test)].groupby(["pair", "label"]).size().to_dict())
    res = run()
    for m in ("ap", "f1"):
        for p in ("mean", *CZ):
            print(f"\n=== {m.upper()} ({p})")
            print(table(res, m, p).round(3).to_string())
