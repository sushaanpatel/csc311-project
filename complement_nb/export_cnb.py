"""Fit the CV-selected CNB on training respondents only and export portable arrays."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.naive_bayes import ComplementNB

from complement_nb.cnb_np import predict_np, predict_proba_np
from evaluation.common import CLASSES, ROOT, load_training, sha256
from preprocess import Preprocessor


def export_model(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    params = {'feature_scores': model.feature_log_prob_,
              'class_log_prior': model.class_log_prior_, 'classes': model.classes_.astype(str)}
    np.savez_compressed(path, **params)
    return params


def fit_and_export(data, configs, out):
    df, _ = load_training(data)
    config = json.loads(Path(configs).read_text())['complement_nb']
    pp = Preprocessor(config['text_setting']).fit(df)
    X = pp.transform(df)
    model = ComplementNB(**config['params']).fit(X, df.label.to_numpy())
    if list(model.classes_) != CLASSES:
        raise ValueError('unexpected label order')
    out = Path(out)
    if out.exists():
        raise FileExistsError('preserve existing export; choose a new output directory')
    out.mkdir(parents=True)
    params = export_model(model, out/'cnb_params.npz')
    pp.save(out/'preprocessor.json')
    np.testing.assert_array_equal(predict_np(params, X), model.predict(X))
    np.testing.assert_allclose(predict_proba_np(params, X), model.predict_proba(X), rtol=1e-11, atol=1e-11)
    manifest = {'model': 'ComplementNB', 'config': config, 'classes': CLASSES,
                'fit_scope': '202 training respondents / 606 rows; validation and test excluded',
                'n_features': X.shape[1], 'n_training_rows': len(df),
                'data_sha256': sha256(data), 'configs_sha256': sha256(configs),
                'preprocessor_source_sha256': sha256(ROOT/'preprocess.py'),
                'preprocessor_sha256': sha256(out/'preprocessor.json'),
                'params_sha256': sha256(out/'cnb_params.npz'),
                'prediction': 'argmax(X @ feature_scores.T); no added multiclass prior',
                'training_parity': 'all 606 labels equal; normalized scores agree to 1e-11',
                'training_headers': list(pd.read_csv(data, nrows=0).columns)}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps({k: manifest[k] for k in ('model', 'n_features', 'fit_scope', 'training_parity')}, indent=2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, default=ROOT/'csc311_project_training_202609.csv')
    ap.add_argument('--configs', type=Path, default=ROOT/'evaluation/results/selected_configs.json')
    ap.add_argument('--out', type=Path, default=ROOT/'complement_nb/artifacts')
    args = ap.parse_args()
    fit_and_export(args.data, args.configs, args.out)
