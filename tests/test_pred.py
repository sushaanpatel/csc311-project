"""Role 2 pred.py acceptance checks (random-forest winner).

Run from repo root:
    python -m pytest tests/test_pred.py -q
    # or
    python tests/test_pred.py
"""
import os
import sys
import tempfile
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pred  # noqa: E402
from forest.forest_np import load_params, predict_np  # noqa: E402
from preprocess import COLUMN_NAMES, TRAINING_HEADERS, Preprocessor  # noqa: E402

ARTIFACT_PARAMS = os.path.join(ROOT, "forest", "artifacts", "forest_params.npz")
ARTIFACT_PREPROC = os.path.join(
    ROOT, "forest", "artifacts", "forest_params_preprocessor.json")
TRAIN_CSV = os.path.join(ROOT, "csc311_project_training_202609.csv")


def _synthetic_csv(path, n=60, with_label=True, with_id=True):
    rows = []
    for i in range(n):
        sport = ["Baseball", "Basketball", "Soccer"][i % 3]
        row = {
            "ease": float(i % 11),
            "strategy": "Agree",
            "injury": "Neutral",
            "individual": "Disagree",
            "where": "Outdoor public space",
            "seasons": "Summer",
            "music": "Pop",
            "food": "hot dogs" if i % 3 == 0 else "pizza",
            "colour": "blue" if i % 3 == 0 else ("orange" if i % 3 == 1 else "green"),
            "song": "take me out" if i % 3 == 0 else "waka",
            "feel": "excited",
            "pay": "$100",
        }
        if with_id:
            row = {"id": i // 3 + 1, **row}
        if with_label:
            row["label"] = sport
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_artifacts_exist_and_classes():
    assert os.path.isfile(ARTIFACT_PARAMS)
    assert os.path.isfile(ARTIFACT_PREPROC)
    pp = Preprocessor().load(ARTIFACT_PREPROC)
    params = load_params(ARTIFACT_PARAMS)
    assert pp.n_features == 706
    assert pp.text_mode == "unigram"
    assert list(params["classes"]) == ["Baseball", "Basketball", "Soccer"]
    assert params["roots"].shape[0] == 200


def test_predict_all_60_rows_under_one_minute():
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "sample.csv")
        _synthetic_csv(path, n=60)
        pred._PP = None
        pred._PARAMS = None
        t0 = time.time()
        labels = pred.predict_all(path)
        elapsed = time.time() - t0
    assert len(labels) == 60
    assert all(lab in ("Baseball", "Basketball", "Soccer") for lab in labels)
    assert elapsed < 60.0, f"took {elapsed:.2f}s"


def test_predict_all_without_label_column():
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "nolabel.csv")
        _synthetic_csv(path, n=6, with_label=False)
        pred._PP = None
        pred._PARAMS = None
        labels = pred.predict_all(path)
    assert len(labels) == 6


def test_predict_all_full_headers_metadata_optional():
    """Staff-style long headers: id/label independently optional, same predictions."""
    rows = []
    for i in range(6):
        sport = ["Baseball", "Basketball", "Soccer"][i % 3]
        rows.append({
            "id": i // 3 + 1,
            "ease": float(i % 11),
            "strategy": "Agree",
            "injury": "Neutral",
            "individual": "Disagree",
            "where": "Outdoor public space",
            "seasons": "Summer",
            "music": "Pop",
            "food": "hot dogs" if i % 3 == 0 else "pizza",
            "colour": "blue" if i % 3 == 0 else ("orange" if i % 3 == 1 else "green"),
            "song": "take me out" if i % 3 == 0 else "waka",
            "feel": "excited",
            "pay": "$100",
            "label": sport,
        })
    short = pd.DataFrame(rows)
    full = short.rename(columns=dict(zip(COLUMN_NAMES, TRAINING_HEADERS)))
    id_h, label_h = TRAINING_HEADERS[0], TRAINING_HEADERS[-1]
    variants = [
        full,
        full.drop(columns=[label_h]),
        full.drop(columns=[id_h]),
        full.drop(columns=[id_h, label_h]),
    ]
    preds = []
    with tempfile.TemporaryDirectory() as td:
        for i, frame in enumerate(variants):
            path = os.path.join(td, f"v{i}.csv")
            frame.to_csv(path, index=False)
            pred._PP = None
            pred._PARAMS = None
            preds.append(pred.predict_all(path))
    assert all(len(p) == 6 for p in preds)
    assert all(p == preds[0] for p in preds)


def test_predict_all_edge_rows():
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "edge.csv")
        _synthetic_csv(path, n=3)
        df = pd.read_csv(path)
        df.loc[0, "song"] = "n/a"
        df.loc[1, "pay"] = "about fifty"
        df.loc[2, "food"] = "zxqv unseenword"
        df.to_csv(path, index=False)
        pred._PP = None
        pred._PARAMS = None
        labels = pred.predict_all(path)
    assert len(labels) == 3


def test_submission_size_under_10mb():
    """Files pred.py needs at runtime (script + preprocess + forest inference + artifacts)."""
    paths = [
        os.path.join(ROOT, "pred.py"),
        os.path.join(ROOT, "preprocess.py"),
        os.path.join(ROOT, "forest", "__init__.py"),
        os.path.join(ROOT, "forest", "forest_np.py"),
        ARTIFACT_PARAMS,
        ARTIFACT_PREPROC,
    ]
    total = sum(os.path.getsize(p) for p in paths)
    assert total <= 10 * 1024 * 1024, f"{total} bytes"


def test_pred_matches_manual_numpy_on_train_if_present():
    """predict_all labels == transform + forest predict_np on every training row."""
    if not os.path.isfile(TRAIN_CSV):
        return
    pred._PP = None
    pred._PARAMS = None
    labels = pred.predict_all(TRAIN_CSV)
    pp = Preprocessor().load(ARTIFACT_PREPROC)
    params = load_params(ARTIFACT_PARAMS)
    X = pp.transform(pd.read_csv(TRAIN_CSV))
    expected = predict_np(params, X).tolist()
    assert labels == expected


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print("ok", fn.__name__)
    print(f"{len(tests)} pred tests passed")
