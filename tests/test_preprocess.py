"""Role 2 preprocessor tests (numpy/pandas only; no sklearn required).

Run from repo root:
    python -m pytest tests/test_preprocess.py -q
    # or
    python tests/test_preprocess.py
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from preprocess import (  # noqa: E402
    COLUMN_NAMES,
    TRAINING_HEADERS,
    Preprocessor,
    parse_price,
)

ARTIFACT_PREPROC = os.path.join(
    ROOT, "forest", "artifacts", "forest_params_preprocessor.json")
TRAIN_CSV = os.path.join(ROOT, "csc311_project_training_202609.csv")


def _toy_df(n_per_class=2, with_label=True):
    rows = []
    for i, sport in enumerate(["Baseball", "Basketball", "Soccer"]):
        for j in range(n_per_class):
            rows.append({
                "id": i + 1,
                "ease": 3 + i,
                "strategy": "Agree",
                "injury": "Neutral",
                "individual": "Disagree",
                "where": "Outdoor public space,Indoor facility",
                "seasons": "Summer,Winter",
                "music": "Pop,Rock",
                "food": "hot dogs and peanuts" if sport == "Baseball" else "pizza wings",
                "colour": "blue" if sport == "Baseball" else ("orange" if sport == "Basketball" else "green"),
                "song": "take me out to the ball game" if sport == "Baseball" else "waka waka",
                "feel": "excited",
                "pay": f"${50 * (j + 1)}",
                "label": sport,
            })
    df = pd.DataFrame(rows)
    if not with_label:
        df = df.drop(columns=["label"])
    return df


def _full_header_df(n=3):
    """Toy rows with official long training headers (includes id + label)."""
    short = _toy_df(n_per_class=1).iloc[:n].reset_index(drop=True)
    return short.rename(columns=dict(zip(COLUMN_NAMES, TRAINING_HEADERS)))


def test_fit_transform_shape_and_finite():
    df = _toy_df()
    pp = Preprocessor("unigram").fit(df)
    X = pp.transform(df)
    assert X.shape == (len(df), pp.n_features)
    assert np.isfinite(X).all()
    assert X.min() >= 0.0


def test_full_headers_id_label_optional_same_matrix():
    """Dropping id and/or label must not shift features when headers are long."""
    if not os.path.isfile(ARTIFACT_PREPROC):
        return
    pp = Preprocessor().load(ARTIFACT_PREPROC)
    full = _full_header_df()
    id_h, label_h = TRAINING_HEADERS[0], TRAINING_HEADERS[-1]
    variants = {
        "all": full,
        "no_label": full.drop(columns=[label_h]),
        "no_id": full.drop(columns=[id_h]),
        "no_id_no_label": full.drop(columns=[id_h, label_h]),
    }
    base = pp.transform(variants["all"])
    assert base.shape == (len(full), 706)
    for name, frame in variants.items():
        X = pp.transform(frame)
        assert X.shape == base.shape, name
        assert np.allclose(X, base), name


def test_save_load_roundtrip():
    df = _toy_df()
    pp = Preprocessor("unigram").fit(df)
    X = pp.transform(df)
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as fh:
        path = fh.name
    try:
        pp.save(path)
        pp2 = Preprocessor().load(path)
        X2 = pp2.transform(df)
        assert pp2.n_features == pp.n_features
        assert np.allclose(X, X2)
    finally:
        os.unlink(path)


def test_works_without_label_column():
    train = _toy_df(with_label=True)
    pp = Preprocessor("unigram").fit(train)
    te = _toy_df(with_label=False)
    X = pp.transform(te)
    assert X.shape[0] == len(te)
    assert np.isfinite(X).all()


def test_missing_text_blanks_and_nonanswers():
    df = _toy_df()
    pp = Preprocessor("unigram").fit(df)
    edge = df.iloc[:1].copy()
    edge["song"] = "n/a"
    edge["food"] = ""
    edge["colour"] = "none"
    edge["feel"] = "-"
    X = pp.transform(edge)
    # last 5 columns are missing flags: food, colour, song, feel, pay
    flags = X[0, -5:]
    assert flags[0] == 1.0  # food blank
    assert flags[1] == 1.0  # colour none
    assert flags[2] == 1.0  # song n/a
    assert flags[3] == 1.0  # feel -


def test_unseen_words_and_options_are_zero():
    df = _toy_df()
    pp = Preprocessor("unigram").fit(df)
    edge = df.iloc[:1].copy()
    edge["food"] = "zxqvblorp qqqxyz"
    edge["where"] = "Completely Unknown Venue"
    X = pp.transform(edge)
    assert np.isfinite(X).all()
    # TF-IDF block for food should be all zeros (no vocab hit) -> flag still 0
    assert X[0, -5] == 0.0  # food present but unseen words


def test_unparseable_pay_sets_flag():
    assert np.isnan(parse_price("about fifty bucks")[0])
    assert np.isnan(parse_price("€20")[0])
    df = _toy_df()
    pp = Preprocessor("unigram").fit(df)
    edge = df.iloc[:1].copy()
    edge["pay"] = "idk maybe a lot"
    X = pp.transform(edge)
    assert X[0, -1] == 1.0  # pay missing flag


def test_bigram_mode_increases_or_equals_features():
    df = _toy_df(n_per_class=3)
    n_uni = Preprocessor("unigram").fit(df).n_features
    n_bi = Preprocessor("unigram+bigram").fit(df).n_features
    assert n_bi >= n_uni


def test_exported_preprocessor_matches_forest_width():
    if not os.path.isfile(ARTIFACT_PREPROC):
        return
    pp = Preprocessor().load(ARTIFACT_PREPROC)
    assert pp.n_features == 706
    assert pp.text_mode == "unigram"


def test_train_csv_transform_if_present():
    """Optional: full training matrix is finite and width matches export."""
    if not os.path.isfile(TRAIN_CSV) or not os.path.isfile(ARTIFACT_PREPROC):
        return
    df = pd.read_csv(TRAIN_CSV)
    pp = Preprocessor().load(ARTIFACT_PREPROC)
    # training respondents only (same as softmax export)
    train_ids = {int(i) for i in open(os.path.join(ROOT, "splits", "split_train_ids.txt"))}
    # accept long or short headers
    id_col = "id" if "id" in df.columns else df.columns[0]
    df = df[df[id_col].isin(train_ids)].reset_index(drop=True)
    X = pp.transform(df)
    assert X.shape == (606, 706)
    assert np.isfinite(X).all()


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print("ok", fn.__name__)
    print(f"{len(tests)} preprocess tests passed")
