"""Fit the preprocessor + best forest and export them as plain arrays for numpy-only inference.

    python -m forest.export_forest            # fit on the 202 training respondents (default)
    python -m forest.export_forest --ids all  # fit on all 290 respondents (final-model option;
                                              # staff allowed merging data after tuning, Nov 24)

Writes forest/artifacts/forest_params.npz and forest_params_preprocessor.json and prints their size.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from forest.tune_forest import DATA, fit_forest, load_df
from preprocess import Preprocessor

OUT = "forest/artifacts/forest_params.npz"


def pack_forest(clf):
    """Concatenate every tree's node arrays into one flat set with global node indices."""
    parts = {k: [] for k in ("feature", "threshold", "left", "right", "value")}
    roots, offset = [], 0
    for est in clf.estimators_:
        t = est.tree_
        leaf = t.children_left == -1
        roots.append(offset)
        parts["feature"].append(np.where(leaf, -1, t.feature))
        parts["threshold"].append(t.threshold)
        parts["left"].append(np.where(leaf, -1, t.children_left + offset))
        parts["right"].append(np.where(leaf, -1, t.children_right + offset))
        # same normalisation as DecisionTreeClassifier.predict_proba
        v = t.value[:, 0, :].copy()
        norm = v.sum(axis=1)[:, None]
        norm[norm == 0.0] = 1.0
        parts["value"].append(v / norm)
        offset += t.node_count
    idx_type = np.int32 if offset < 2**31 else np.int64
    return {"roots": np.array(roots, dtype=idx_type),
            "feature": np.concatenate(parts["feature"]).astype(np.int32),
            "threshold": np.concatenate(parts["threshold"]).astype(np.float64),
            "left": np.concatenate(parts["left"]).astype(idx_type),
            "right": np.concatenate(parts["right"]).astype(idx_type),
            "value": np.concatenate(parts["value"]).astype(np.float64),
            "classes": clf.classes_.astype(str)}


def fit_and_export(ids, config, out=OUT):
    """Fit on respondents `ids`; write the packed forest to `out` and the preprocessor beside it."""
    pp = Preprocessor(config["text_mode"])
    clf, X = fit_forest(pp, load_df(ids), config["max_depth"], config["min_samples_leaf"])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, **pack_forest(clf))
    pp.save(out.replace(".npz", "_preprocessor.json"))
    return pp, clf, X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", choices=["train", "all"], default="train")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    cfg = json.load(open("forest/results/forest_best_config.json"))
    if a.ids == "train":
        ids = [i for v in json.load(open("folds.json")).values() for i in v]
    else:
        ids = sorted(pd.read_csv(DATA).iloc[:, 0].unique())
    _, clf, X = fit_and_export(ids, cfg, a.out)
    # sklearn's labels for the rows it was fit on, keyed by row index in the official CSV,
    # so tools/check_pred.py --reference can test a pred.py built on this export
    raw_ids = pd.read_csv(DATA).iloc[:, 0]
    rows = np.flatnonzero(raw_ids.isin(ids).to_numpy())
    pd.DataFrame({"row": rows, "expected": clf.predict(X)}).to_csv(
        a.out.replace("_params.npz", "_reference.csv"), index=False)
    pre = a.out.replace(".npz", "_preprocessor.json")
    sizes = {p: os.path.getsize(p) for p in (a.out, pre)}
    nodes = sum(e.tree_.node_count for e in clf.estimators_)
    print(f"fit on {len(ids)} respondents; {len(clf.estimators_)} trees, {nodes} nodes")
    for p, s in sizes.items():
        print(f"{p}: {s / 1e6:.2f} MB")
    print(f"total: {sum(sizes.values()) / 1e6:.2f} MB (limit 10 MB for all submitted files)")


if __name__ == "__main__":
    main()
