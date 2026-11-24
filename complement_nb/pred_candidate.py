"""CNB integration candidate, not the team's selected final pred.py.

Only stdlib/numpy/pandas imports. Paths are relative to this file, not cwd.
Run from root: python -m complement_nb.pred_candidate input.csv
Role 2 can reuse the params and predictor when selecting the final model.
"""
import json
import sys
from pathlib import Path

import pandas as pd

from complement_nb.cnb_np import load_params, predict_np
from preprocess import COLUMN_NAMES, Preprocessor

ARTIFACTS = Path(__file__).resolve().parent/'artifacts'


def predict_all(csv_filename):
    df = pd.read_csv(csv_filename)
    manifest = json.loads((ARTIFACTS/'manifest.json').read_text())
    # Match by exact training header names, not their position. ID/label are optional.
    names = dict(zip(manifest['training_headers'], COLUMN_NAMES))
    df = df.rename(columns=names)
    missing = set(COLUMN_NAMES[1:13]) - set(df.columns)
    if missing:
        raise ValueError(f'missing required feature columns: {sorted(missing)}')
    if df.empty:
        return []
    pp = Preprocessor().load(ARTIFACTS/'preprocessor.json')
    params = load_params(ARTIFACTS/'cnb_params.npz')
    return predict_np(params, pp.transform(df)).tolist()


if __name__ == '__main__':
    print(predict_all(sys.argv[1]))
