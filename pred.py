"""MarkUs prediction entrypoint (Role 2).

    from pred import predict_all
    labels = predict_all("path/to/rows.csv")

Allowed imports: Python stdlib, numpy, and pandas only.
Current winner: random forest (unigram, unlimited depth, leaf size 1, 200 trees)
exported under forest/artifacts/. Softmax / CNB exports remain available if the
team re-freezes; point ARTIFACT_* at the chosen family's files and swap the
numpy predictor import.
"""
from pathlib import Path

import pandas as pd

from forest.forest_np import load_params, predict_np
from preprocess import Preprocessor

ROOT = Path(__file__).resolve().parent
ARTIFACT_PARAMS = ROOT / "forest" / "artifacts" / "forest_params.npz"
ARTIFACT_PREPROC = ROOT / "forest" / "artifacts" / "forest_params_preprocessor.json"

_PP = None
_PARAMS = None


def _load():
    global _PP, _PARAMS
    if _PP is None:
        if not ARTIFACT_PARAMS.is_file() or not ARTIFACT_PREPROC.is_file():
            raise FileNotFoundError(
                f"missing prediction artifacts:\n  {ARTIFACT_PARAMS}\n  {ARTIFACT_PREPROC}")
        _PP = Preprocessor().load(ARTIFACT_PREPROC)
        _PARAMS = load_params(ARTIFACT_PARAMS)
    return _PP, _PARAMS


def predict_all(csv_filename):
    """Return one sport label (str) per row of the CSV named by csv_filename."""
    pp, params = _load()
    df = pd.read_csv(csv_filename)
    if df.empty:
        return []
    X = pp.transform(df)
    return predict_np(params, X).tolist()


if __name__ == "__main__":
    import sys
    import time

    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} path/to.csv", file=sys.stderr)
        sys.exit(2)
    t0 = time.time()
    labels = predict_all(sys.argv[1])
    print(f"{len(labels)} predictions in {time.time() - t0:.3f}s")
    for lab in labels[:10]:
        print(lab)
    if len(labels) > 10:
        print("...")
