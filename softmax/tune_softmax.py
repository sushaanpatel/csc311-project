"""Grouped-CV tuning of softmax regression (sklearn LogisticRegression, lbfgs, L2).
Training respondents only (the union of folds.json); validation/test respondents are never read.
"""
import argparse
import itertools
import json
import os
import platform
import time
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from preprocess import Preprocessor, _short_names

DATA = "csc311_project_training_202609.csv"
SEED = 311
CLASSES = ["Baseball", "Basketball", "Soccer"]
DEFAULT_GRID = [0.001, 0.01, 0.1, 1, 10, 100]


def load_df(ids):
    """Rows of the given respondent ids, short column names."""
    df = _short_names(pd.read_csv(DATA))
    return df[df.id.isin(ids)].reset_index(drop=True)


def make_model(C):
    # seed is moot for lbfgs (deterministic) but kept explicit
    return LogisticRegression(solver="lbfgs", penalty="l2", fit_intercept=True, C=C,
                              max_iter=2000, random_state=SEED)


def fit_checked(pp, df, C):
    """Fit preprocessor + model on df; raise on non-convergence. Returns (clf, X)."""
    X = pp.fit(df).transform(df)
    clf = make_model(C)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        clf.fit(X, df["label"].to_numpy())
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        raise RuntimeError(f"lbfgs did not converge (C={C}, n_iter={clf.n_iter_})")
    return clf, X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=float, nargs="+", default=DEFAULT_GRID)
    ap.add_argument("--text-modes", nargs="+", default=["unigram", "unigram+bigram"])
    ap.add_argument("--out", default="softmax/results/")
    ap.add_argument("--smoke", action="store_true", help="one candidate: C=1, unigram")
    a = ap.parse_args()
    if a.smoke:
        a.grid, a.text_modes = [1.0], ["unigram"]
    os.makedirs(a.out, exist_ok=True)

    folds = {int(k): v for k, v in json.load(open("folds.json")).items()}
    df = load_df([i for v in folds.values() for i in v])
    assert len(df) == 606

    rows = []
    for mode, C in itertools.product(a.text_modes, a.grid):
        for k, held in folds.items():
            is_held = df.id.isin(held)
            tr, te = df[~is_held], df[is_held]
            t0 = time.time()
            pp = Preprocessor(mode)
            clf, _ = fit_checked(pp, tr, C)
            pred = clf.predict(pp.transform(te))
            y = te["label"].to_numpy()
            p, r, _, _ = precision_recall_fscore_support(y, pred, labels=CLASSES, zero_division=0)
            rows.append({
                "model": "softmax", "text_setting": mode, "hyperparameter": "C", "value": C,
                "fold": k, "macro_f1": f1_score(y, pred, labels=CLASSES, average="macro"),
                "accuracy": accuracy_score(y, pred),
                **{f"precision_{c.lower()}": v for c, v in zip(CLASSES, p)},
                **{f"recall_{c.lower()}": v for c, v in zip(CLASSES, r)},
                "n_iter": int(clf.n_iter_[0]), "converged": True,
                "seconds": round(time.time() - t0, 3),
                "n_features": clf.coef_.shape[1]})
            print(mode, C, "fold", k, f"F1={rows[-1]['macro_f1']:.3f}", flush=True)

    folds_df = pd.DataFrame(rows)
    folds_df.drop(columns="n_features").to_csv(f"{a.out}/softmax_folds.csv", index=False)
    summary = (folds_df.groupby(["model", "text_setting", "hyperparameter", "value"])
               .agg(macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
                    accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
                    n_features=("n_features", "first")).reset_index())
    summary.to_csv(f"{a.out}/softmax_summary.csv", index=False)
    with open(f"{a.out}/softmax_env.txt", "w") as fh:
        fh.write(f"python {platform.python_version()}\nsklearn {sklearn.__version__}\n"
                 f"numpy {np.__version__}\npandas {pd.__version__}\n"
                 f"split/fold seed {SEED}\nLogisticRegression random_state {SEED} (lbfgs is deterministic)\n")


if __name__ == "__main__":
    main()
