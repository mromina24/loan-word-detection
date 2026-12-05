"""Run the whole Czech pipeline in one go, for every pair in language-pairs-czech.json.

  1  make-datasets-czech.ipynb        Loans / Synonyms / Hard-Negatives / Randoms
                                      (existing files are skipped by the notebook)
  2  remove-overlaps.ipynb            drop synonyms / hard negatives with the same English meaning
  3  check the 4 dataset files of every pair
  4  make-train-test-splits-czech.ipynb  -> Datasets/production_train_test
  5  copy the splits to Datasets/train_test_split
  6  get_logits_cos_sims-czech.ipynb  old features (paper MLP logits, mBERT, XLM) in train_test_split
  7  copy them back to production_train_test (feature_pipeline reads the old features from there)
  8  move old features / per-pair attention models / results to _backup/<date>/
  9  feature_pipeline.py               attention logits + mmBERT, GTE, XLM-R, BGE-M3
  10 evaluation.py                     LR / SVM / RF / XGB, seed 0, all feature sets
  11 evaluation.py                     RF / XGB, seeds 0-4, main feature sets
  12 significance.py, clean_eval.py, error_analysis.py

Run from the notebooks/ folder in a normal terminal (not from Claude Code, so it is
not stopped when memory is low):

    ..\\.venv\\Scripts\\python.exe run_czech_pipeline.py

The script stops at the first error. Fix it, then continue from that step, e.g.:

    ..\\.venv\\Scripts\\python.exe run_czech_pipeline.py --from 9

`--list` only prints the steps.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

NB = Path(__file__).resolve().parent
ROOT = NB.parent
PY = sys.executable
PAIRS = list(json.loads((ROOT / "language-pairs-czech.json").read_text(encoding="utf8")))
SPLITS = ["alldata", "balanced", "realdist"]
KINDS = ["Loans", "Synonyms", "Hard-Negatives", "Randoms"]
PROD = ROOT / "Datasets" / "production_train_test"
TTS = ROOT / "Datasets" / "train_test_split"
BACKUP = ROOT / "_backup" / time.strftime("%Y%m%d-%H%M")
ENV = {**os.environ, "PYTHONUTF8": "1"}
SEED_FEATURES = ["paper", "phon", "attn_shared", "attn_shared+old", "attn_shared+mmbert_gte", "attn_shared+gte",
                 "attn_shared+xlmr", "attn_shared+bgem3", "attn_shared+gte_bgem3"]


def notebook(name: str) -> None:
    subprocess.run([PY, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    "--ExecutePreprocessor.timeout=-1", name], cwd=NB, env=ENV, check=True)


def script(*args: str) -> None:
    subprocess.run([PY, *args], cwd=NB, env=ENV, check=True)


def split_files(root: Path, pair: str):
    for s in SPLITS:
        for part in ("train", "test"):
            yield root / pair / s / f"{pair}-{part}_production_{s}.csv"


def check_data() -> None:
    for pair in PAIRS:
        for kind in KINDS:
            path = ROOT / "Datasets" / kind / f"{pair}-{kind}.csv"
            if not path.exists():
                raise FileNotFoundError(f"missing {path}")
            d = pd.read_csv(path)
            star = sum(d[c].astype(str).str.contains(r"\*", regex=True).sum()
                       for c in ("original_word", "original_word_epitran", "loan_word_epitran") if c in d)
            print(f"  {pair:15s} {kind:15s} rows {len(d):6d}   cells with '*': {star}")


def make_split_dirs() -> None:
    for root in (PROD, TTS):
        for pair in PAIRS:
            for s in SPLITS:
                (root / pair / s).mkdir(parents=True, exist_ok=True)


def copy_splits(src: Path, dst: Path) -> None:
    for pair in PAIRS:
        for f in split_files(src, pair):
            target = dst / f.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)
        print(f"  {pair}: {src.name} -> {dst.name}")


def move_aside() -> None:
    """Old features, per-pair attention models and results would be reused (they are
    skipped / loaded if present), so move them out of the way instead of deleting."""
    paths = [ROOT / "Datasets" / "features" / p for p in PAIRS]
    paths += [ROOT / "torch_models" / "attention" / f"{p}{suffix}" for p in PAIRS for suffix in (".pt", "-history.json")]
    paths += [ROOT / "Final_results" / "czech_features"]
    for path in paths:
        if path.exists():
            target = BACKUP / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(target))
            print(f"  moved {path.relative_to(ROOT)} -> {target.relative_to(ROOT)}")


STEPS = [
    ("make datasets", lambda: notebook("make-datasets-czech.ipynb")),
    ("remove overlaps", lambda: notebook("remove-overlaps.ipynb")),
    ("check datasets", check_data),
    ("train/test splits", lambda: (make_split_dirs(), notebook("make-train-test-splits-czech.ipynb"))),
    ("copy splits to train_test_split", lambda: copy_splits(PROD, TTS)),
    ("old features (paper logits, mBERT, XLM)", lambda: notebook("get_logits_cos_sims-czech.ipynb")),
    ("copy old features to production_train_test", lambda: copy_splits(TTS, PROD)),
    ("move old features / models / results aside", move_aside),
    ("feature pipeline", lambda: script("feature_pipeline.py", "--pairs", "czech",
                                        "--models", "mmbert", "gte", "xlmr", "bgem3")),
    ("evaluation, all classifiers", lambda: script("evaluation.py", "--classifiers", "LR", "SVM", "RF", "XGB")),
    ("evaluation, 5 seeds", lambda: script("evaluation.py", "--features", *SEED_FEATURES,
                                           "--classifiers", "RF", "XGB", "--seeds", "0", "1", "2", "3", "4")),
    ("bootstrap, clean data, error analysis", lambda: (script("significance.py"), script("clean_eval.py"),
                                                       script("error_analysis.py"))),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", type=int, default=1, help="start at this step (1-based)")
    ap.add_argument("--list", action="store_true", help="only print the steps")
    a = ap.parse_args()
    print("pairs:", PAIRS)
    for i, (name, _) in enumerate(STEPS, 1):
        print(f"  {i:2d}. {name}")
    if a.list:
        return
    t_all = time.time()
    for i, (name, fn) in enumerate(STEPS, 1):
        if i < a.start:
            continue
        print(f"\n=== [{i}/{len(STEPS)}] {name}   ({time.strftime('%H:%M')})", flush=True)
        t0 = time.time()
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - report the step and stop
            print(f"\n!!! step {i} ({name}) failed: {e}\n    after fixing it, continue with:  "
                  f"python run_czech_pipeline.py --from {i}", flush=True)
            sys.exit(1)
        print(f"=== step {i} done in {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"\nall done in {(time.time() - t_all) / 3600:.1f} h")


if __name__ == "__main__":
    main()
