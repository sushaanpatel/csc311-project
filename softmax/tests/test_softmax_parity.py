"""Run from repo root: python -m pytest tests  (or python tests/test_softmax_parity.py)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from preprocess import TEXT_FIELDS  # noqa: E402
from softmax.softmax_np import predict_np, predict_proba_np  # noqa: E402
from softmax.tune_softmax import fit_checked, load_df, make_model  # noqa: E402,F401
from preprocess import Preprocessor  # noqa: E402

CFG = ("softmax/results/softmax_best_config.json")


def test_parity():
    cfg = json.load(open(CFG)) if os.path.exists(CFG) else {"text_mode": "unigram", "C": 1.0}
    ids = [i for v in json.load(open("folds.json")).values() for i in v]
    df = load_df(ids)
    pp = Preprocessor(cfg["text_mode"])
    clf, X = fit_checked(pp, df, cfg["C"])
    params = {"W": clf.coef_, "b": clf.intercept_, "classes": clf.classes_.astype(str)}

    missing = df.iloc[:3].copy()
    missing[TEXT_FIELDS] = np.nan                       # row with missing text
    unseen = df.iloc[:3].copy()
    unseen[TEXT_FIELDS] = "zxqv blorptastic"            # row with unseen words
    for frame in (df, missing, unseen):
        Xf = pp.transform(frame)
        assert (predict_np(params, Xf) == clf.predict(Xf)).all()
        assert np.abs(predict_proba_np(params, Xf) - clf.predict_proba(Xf)).max() < 1e-9


if __name__ == "__main__":
    test_parity()
    print("parity OK")
