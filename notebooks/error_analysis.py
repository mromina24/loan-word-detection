"""Error analysis on the Czech test sets (zero-shot, alldata, Random Forest).

Uses the per-word predictions saved by significance.py and answers:

  1. error rate per word type (loan / hard_negative / random / synonym) for the
     main pipeline stages;
  2. which loans the BGE-M3 model finds that the old mBERT/XLM model missed
     (and vice versa);
  3. how many of the remaining errors come from data problems:
       - Czech-German: source given as a reconstructed proto-form ("*fintô")
         instead of a German word,
       - Czech-English: English IPA failed (eng-to-ipa marks unknown words with
         a trailing "*", e.g. "cybernetics*"), so the phonetic features are wrong.

Outputs (Final_results/czech_features/):
  error_rates.csv, errors_best_model.csv, fixed_by_bgem3.csv
"""

from __future__ import annotations

import pandas as pd

import evaluation as ev
import significance as sg

SETTING, SPLIT, CLF = "zero_shot", "alldata", "RF"
STAGES = {"paper": "paper", "attn+old": "attn_shared+old",
          "attn (no semantics)": "attn_shared", "attn+bgem3": "attn_shared+bgem3"}
SHOW = ["pair", "label", "loan_word", "original_word", "loan_word_epitran", "original_word_epitran",
        "loan_english", "original_english", "plain Levenshtein", "DNN_logits_shared",
        "cos_mbert_old", "cos_xlm_old", "cos_bgem3"]


def merged() -> pd.DataFrame:
    """Czech test words with features + predictions of every pipeline stage."""
    pairs = ["Czech-German", "Czech-English"]  # same order as the saved predictions
    df = pd.concat([ev.frame(p, SPLIT, "test").assign(pair=p) for p in pairs], ignore_index=True)
    df["y"] = df["label_bin"]
    df["broken_source"] = (df["original_word"].astype(str).str.startswith("*")
                           | df["original_word_epitran"].astype(str).str.endswith("*"))
    for name, fs in STAGES.items():
        p = sg.predictions(SETTING, SPLIT, fs, CLF)
        if not (p["loan_word"].astype(str).values == df["loan_word"].astype(str).values).all():
            raise ValueError(f"predictions of {fs} are not aligned with the test features")
        df[f"pred[{name}]"] = p["pred"].values
        df[f"score[{name}]"] = p["score"].values
    return df


def run(save: bool = True) -> dict[str, pd.DataFrame]:
    df = merged()
    best, old = df["pred[attn+bgem3]"], df["pred[attn+old]"]
    loans = df["y"] == 1
    scores = ["score[attn+old]", "score[attn+bgem3]"]

    rates = pd.DataFrame({name: (df[f"pred[{name}]"] != df["y"]).groupby(df["label"]).mean() for name in STAGES})
    rates.insert(0, "n", df.groupby("label").size())

    fixed = df[loans & (best == 1) & (old == 0)][SHOW + scores]
    broken_by = df[loans & (best == 0) & (old == 1)][SHOW + scores]
    errors = df[best != df["y"]].assign(error=lambda d: d["y"].map({1: "missed loan", 0: "false positive"}))
    errors = errors[["error", "broken_source"] + SHOW + ["score[attn+bgem3]"]]

    # recall of the best model on loans with clean vs broken source data
    g = df[loans].groupby("broken_source")["pred[attn+bgem3]"]
    recall = pd.DataFrame({"loans": g.size(), "found": g.sum()})
    recall["recall"] = recall["found"] / recall["loans"]
    recall.index = recall.index.map({False: "clean source", True: "broken source (*)"})

    if save:
        rates.to_csv(ev.RESULTS_DIR / "error_rates.csv")
        errors.to_csv(ev.RESULTS_DIR / "errors_best_model.csv", index=False)
        fixed.to_csv(ev.RESULTS_DIR / "fixed_by_bgem3.csv", index=False)
    return {"error_rates": rates, "recall_by_source_quality": recall, "fixed_by_bgem3": fixed,
            "broken_by_bgem3": broken_by, "errors": errors}


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 28)
    for k, v in run().items():
        print(f"\n=== {k}")
        print(v.round(3).to_string())
