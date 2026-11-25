"""Grouped-CV tuning of the random forest (sklearn RandomForestClassifier).

Grid (roles doc / proposal Table 2): max_depth {4, 8, None} x min_samples_leaf {1, 5}
x text setting {unigram, unigram+bigram} = 12 candidates x 5 folds = 60 fits.
Fixed settings (proposal 2.1): 200 bootstrap trees, sqrt feature sampling, seed 311, 1 worker.

Training respondents only (the union of folds.json); validation/test respondents are never read.
The preprocessor is refit inside every fold on that fold's training rows only.
Run from the repo root:  python -m forest.tune_forest   (add --smoke for one quick candidate)
"""
import argparse
import itertools
import json
import os
import platform
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from preprocess import Preprocessor, _short_names

DATA = "csc311_project_training_202609.csv"
SEED = 311
CLASSES = ["Baseball", "Basketball", "Soccer"]
N_TREES = 200
DEPTHS = [4, 8, None]          # None = unlimited
LEAVES = [1, 5]
TEXT_MODES = ["unigram", "unigram+bigram"]


def load_df(ids):
    """Rows of the given respondent ids, short column names."""
    df = _short_names(pd.read_csv(DATA))
    return df[df.id.isin(ids)].reset_index(drop=True)


def make_model(max_depth, min_samples_leaf):
    return RandomForestClassifier(n_estimators=N_TREES, max_depth=max_depth,
                                  min_samples_leaf=min_samples_leaf, max_features="sqrt",
                                  bootstrap=True, random_state=SEED, n_jobs=1)


def fit_forest(pp, df, max_depth, min_samples_leaf):
    """Fit preprocessor + forest on df. Returns (clf, X)."""
    X = pp.fit(df).transform(df)
    clf = make_model(max_depth, min_samples_leaf)
    clf.fit(X, df["label"].to_numpy())
    assert list(clf.classes_) == CLASSES, clf.classes_
    return clf, X


def depth_label(d):
    return "None" if d is None else str(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="forest/results/")
    ap.add_argument("--smoke", action="store_true", help="one candidate: depth 8, leaf 1, unigram")
    a = ap.parse_args()
    grid = list(itertools.product(TEXT_MODES, DEPTHS, LEAVES))
    if a.smoke:
        grid = [("unigram", 8, 1)]
    os.makedirs(a.out, exist_ok=True)

    folds = {int(k): v for k, v in json.load(open("folds.json")).items()}
    df = load_df([i for v in folds.values() for i in v])
    assert len(df) == 606

    rows = []
    for mode, depth, leaf in grid:
        for k, held in folds.items():
            is_held = df.id.isin(held)
            tr, te = df[~is_held], df[is_held]
            t0 = time.time()
            pp = Preprocessor(mode)
            clf, X_tr = fit_forest(pp, tr, depth, leaf)
            pred = clf.predict(pp.transform(te))
            y = te["label"].to_numpy()
            p, r, _, _ = precision_recall_fscore_support(y, pred, labels=CLASSES, zero_division=0)
            nodes = [e.tree_.node_count for e in clf.estimators_]
            rows.append({
                "model": "random_forest", "text_setting": mode,
                "hyperparameter": "max_depth,min_samples_leaf",
                "value": f"{depth_label(depth)},{leaf}",
                "max_depth": depth_label(depth), "min_samples_leaf": leaf, "fold": k,
                "macro_f1": f1_score(y, pred, labels=CLASSES, average="macro"),
                "accuracy": accuracy_score(y, pred),
                **{f"precision_{c.lower()}": v for c, v in zip(CLASSES, p)},
                **{f"recall_{c.lower()}": v for c, v in zip(CLASSES, r)},
                "train_accuracy": accuracy_score(tr["label"], clf.predict(X_tr)),
                "mean_tree_depth": float(np.mean([e.get_depth() for e in clf.estimators_])),
                "total_nodes": int(sum(nodes)),
                "n_features": X_tr.shape[1],
                "seconds": round(time.time() - t0, 3)})
            print(mode, f"depth={depth_label(depth)}", f"leaf={leaf}", "fold", k,
                  f"F1={rows[-1]['macro_f1']:.3f}", flush=True)

    folds_df = pd.DataFrame(rows)
    folds_df.to_csv(f"{a.out}/forest_folds.csv", index=False)
    summary = (folds_df.groupby(["model", "text_setting", "hyperparameter", "value",
                                 "max_depth", "min_samples_leaf"])
               .agg(macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
                    accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
                    train_accuracy_mean=("train_accuracy", "mean"),
                    total_nodes_mean=("total_nodes", "mean"),
                    n_features=("n_features", "mean")).reset_index())
    summary.to_csv(f"{a.out}/forest_summary.csv", index=False)
    with open(f"{a.out}/forest_env.txt", "w") as fh:
        fh.write(f"python {platform.python_version()}\nsklearn {sklearn.__version__}\n"
                 f"numpy {np.__version__}\npandas {pd.__version__}\n"
                 f"split/fold seed {SEED}\nRandomForestClassifier n_estimators={N_TREES}, "
                 f"max_features=sqrt, bootstrap=True, random_state={SEED}, n_jobs=1\n")


if __name__ == "__main__":
    main()
