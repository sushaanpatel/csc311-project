"""Data boundaries, fixed label order, metrics and selection shared by Role 4."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from preprocess import _short_names

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ['Baseball', 'Basketball', 'Soccer']
SEED = 311


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(65536), b''):
            digest.update(block)
    return digest.hexdigest()


def experiment_data(results, override=None):
    """Resolve the exact experiment CSV before joining OOF source-row positions."""
    metadata = json.loads((Path(results)/'environment.json').read_text())
    path = Path(override or metadata.get('data_path') or ROOT/'csc311_project_training_202609.csv')
    if sha256(path) != metadata['data_sha256']:
        raise ValueError('CSV hash differs from the experiment; source-row joins would be invalid')
    return path


def validate_folds(folds, train_ids, val_ids=(), test_ids=()):
    """Fail closed if held-out respondents enter tuning or a CV fold is malformed."""
    if len(folds) != 5:
        raise ValueError('exactly five grouped folds are required')
    train, val, test = map(set, (train_ids, val_ids, test_ids))
    if train & val or train & test or val & test:
        raise ValueError('train/validation/test respondent overlap')
    seen = []
    for ids in folds.values():
        if not ids:
            raise ValueError('empty held-out fold')
        seen.extend(ids)
    if len(seen) != len(set(seen)) or set(seen) != train:
        raise ValueError('folds must partition training respondents exactly once')


def load_training(data=None):
    ids = {}
    for split in ('train', 'val', 'test'):
        ids[split] = [int(s) for s in (ROOT / 'splits' / f'split_{split}_ids.txt').read_text().split()]
        if len(ids[split]) != len(set(ids[split])):
            raise ValueError(f'duplicate respondent in {split} manifest')
    folds = json.loads((ROOT / 'folds.json').read_text())
    validate_folds(folds, ids['train'], ids['val'], ids['test'])
    raw = _short_names(pd.read_csv(data or ROOT / 'csc311_project_training_202609.csv'))
    # Filter immediately. No held-out features or targets are analyzed or fitted.
    df = raw[raw['id'].isin(ids['train'])].copy()
    df['source_row'] = df.index
    df = df.reset_index(drop=True)
    if set(df.id) != set(ids['train']) or len(df) != 606 or len(ids['train']) != 202:
        raise ValueError('training CSV must match the committed 202-person/606-row split')
    if set(df.label) != set(CLASSES) or not df.groupby('id').size().eq(3).all():
        raise ValueError('expected three class-labelled rows per training respondent')
    per_person = df.groupby('id').label.agg(lambda labels: set(labels) == set(CLASSES))
    if not per_person.all():
        raise ValueError('each training respondent must have one row per class')
    return df, folds


def metrics(y, pred):
    if len(y) == 0 or len(y) != len(pred):
        raise ValueError('metrics require nonempty equally sized targets/predictions')
    if not set(y) <= set(CLASSES) or not set(pred) <= set(CLASSES):
        raise ValueError('unknown class label')
    p, r, f, support = precision_recall_fscore_support(
        y, pred, labels=CLASSES, zero_division=0)
    cm = confusion_matrix(y, pred, labels=CLASSES)
    result = {'accuracy': float(accuracy_score(y, pred)), 'macro_f1': float(np.mean(f))}
    for i, c in enumerate(CLASSES):
        result.update({f'precision_{c.lower()}': float(p[i]),
                       f'recall_{c.lower()}': float(r[i]),
                       f'f1_{c.lower()}': float(f[i]), f'support_{c.lower()}': int(support[i])})
        for j, other in enumerate(CLASSES):
            result[f'cm_{c}_{other}'] = int(cm[i, j])
    return result


def select_candidate(summary):
    """Existing softmax tie policy, extended deterministically to every family."""
    if summary.empty or summary['n_folds'].ne(5).any():
        raise ValueError('selection requires complete five-fold results')
    near = summary[summary.macro_f1_mean >= summary.macro_f1_mean.max() - .005]
    return near.sort_values(['accuracy_mean', 'n_features_mean', 'config_id'],
                            ascending=[False, True, True]).iloc[0]


def config_id(family, mode, params):
    key = json.dumps(params, sort_keys=True, separators=(',', ':'))
    return f'{family}__{mode.replace("+", "_")}__{hashlib.sha256(key.encode()).hexdigest()[:10]}'
