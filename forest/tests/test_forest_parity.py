"""numpy forest == sklearn forest, on every training row plus edge cases.

Run from the repo root:  python -m forest.tests.test_forest_parity   (or python -m pytest forest/tests)
Checks labels are identical and probabilities agree to the last bit (max |diff| == 0), using
parameters read back from the saved .npz so the export round-trip is covered too.
"""
import json
import os
import tempfile
import time

import numpy as np

from forest.export_forest import fit_and_export
from forest.forest_np import load_params, predict_np, predict_proba_np
from forest.tune_forest import load_df
from preprocess import TEXT_FIELDS

CFG = "forest/results/forest_best_config.json"


def edge_frames(df):
    """Rows with blank text, unseen words, unseen options, unparseable pay and all-blank answers."""
    base = df.iloc[:6].copy()
    blank_text = base.copy()
    blank_text[TEXT_FIELDS] = np.nan
    unseen_words = base.copy()
    unseen_words[TEXT_FIELDS] = "zxqv blorptastic quuxwords"
    unseen_options = base.copy()
    for col in ("where", "seasons", "music"):
        unseen_options[col] = "Moon base,Underwater"
    bad_pay = base.copy()
    bad_pay["pay"] = ["a lot", "", "€50", "100-200-300", "free!!", "idk maybe"]
    all_blank = base.copy()
    all_blank.loc[:, "ease":"pay"] = np.nan
    return {"blank_text": blank_text, "unseen_words": unseen_words,
            "unseen_options": unseen_options, "bad_pay": bad_pay, "all_blank": all_blank}


def at_threshold_matrix(X, params, rng, n=500):
    """Copies of training rows with one feature set exactly to a split threshold (tests `<=`)."""
    internal = np.flatnonzero(params["feature"] >= 0)
    Xe = X[rng.integers(0, len(X), n)].copy()
    nodes = rng.choice(internal, n)
    Xe[np.arange(n), params["feature"][nodes]] = params["threshold"][nodes]
    return Xe


def check(name, clf, params, X):
    same = (predict_np(params, X) == clf.predict(X)).all()
    diff = np.abs(predict_proba_np(params, X) - clf.predict_proba(X)).max()
    assert same and diff == 0.0, f"{name}: labels equal={same}, max prob diff={diff}"
    print(f"  {name:16s} rows={len(X):4d}  labels identical, max prob diff = {diff}")


def test_parity():
    cfg = json.load(open(CFG))
    ids = [i for v in json.load(open("folds.json")).values() for i in v]
    df = load_df(ids)
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "forest_params.npz")
        pp, clf, X = fit_and_export(ids, cfg, out)
        params = load_params(out)               # round-trip through the saved file
    check("train rows", clf, params, X)
    for name, frame in edge_frames(df).items():
        check(name, clf, params, pp.transform(frame))
    check("at thresholds", clf, params, at_threshold_matrix(X, params, np.random.default_rng(311)))

    t0 = time.time()
    predict_np(params, X[:60])
    print(f"  numpy predict on 60 rows: {time.time() - t0:.3f}s")


if __name__ == "__main__":
    test_parity()
    print("forest parity OK")
