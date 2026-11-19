"""Fit preprocessor + best softmax on the 202 training respondents; save numpy params."""
import json
import os

import numpy as np

from preprocess import Preprocessor
from softmax.tune_softmax import fit_checked, load_df


def fit_and_export(ids, config, out):
    """Fit on respondents `ids`, write W, b, classes to `out` (+ preprocessor json beside it)."""
    pp = Preprocessor(config["text_mode"])
    clf, _ = fit_checked(pp, load_df(ids), config["C"])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, W=clf.coef_, b=clf.intercept_, classes=clf.classes_.astype(str))
    pp.save(out.replace(".npz", "_preprocessor.json"))
    return pp, clf


if __name__ == "__main__":
    cfg = json.load(open("softmax/results/softmax_best_config.json"))
    ids = [i for v in json.load(open("folds.json")).values() for i in v]
    fit_and_export(ids, cfg, "softmax/artifacts/softmax_params.npz")
