"""Run all candidate models on existing train-only grouped folds, serially.

From repo root: python -m evaluation.run_experiments
No validation/internal-test evaluation is performed by this command.
"""
import argparse
import csv
import importlib.metadata
import itertools
import json
import platform
import subprocess
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.naive_bayes import ComplementNB
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits

from evaluation.common import ROOT, SEED, config_id, load_training, metrics, select_candidate, sha256
from preprocess import Preprocessor
from softmax.tune_softmax import make_model
from forest.tune_forest import make_model as make_forest_model, N_TREES

GRID = [.001, .01, .1, 1., 10., 100.]


def candidates(mode, families, smoke=False):
    out = []
    for family in families:
        if family == 'complement_nb':
            params = [{'alpha': a, 'norm': False} for a in ([1.] if smoke else GRID)]
        elif family == 'softmax':
            params = [{'C': c} for c in ([.1] if smoke else GRID)]
        elif family == 'random_forest':
            params = [{'max_depth': d, 'min_samples_leaf': leaf, 'n_estimators': 200}
                      for d, leaf in ([(8, 1)] if smoke else itertools.product([4, 8, None], [1, 5]))]
        elif family == 'knn':
            params = [{'n_neighbors': k} for k in ([5] if smoke else [1, 3, 5, 7, 11, 15, 21, 31])]
        elif family == 'majority':
            params = [{}] if mode == 'unigram' else []
        else:
            raise ValueError(f'unknown model family {family}')
        out += [{'model': family, 'text_setting': mode, 'params': p,
                 'config_id': config_id(family, mode, p)} for p in params]
    return out


def model_for(candidate):
    family, p = candidate['model'], candidate['params']
    if family == 'complement_nb':
        return ComplementNB(**p)
    if family == 'softmax':
        return make_model(p['C'])
    if family == 'random_forest':
        if p['n_estimators'] != N_TREES:
            raise ValueError('forest candidate must match the deployment factory tree count')
        return make_forest_model(p['max_depth'], p['min_samples_leaf'])
    if family == 'knn':
        return KNeighborsClassifier(**p, weights='uniform', metric='euclidean', algorithm='brute', n_jobs=1)
    if family == 'majority':
        return DummyClassifier(strategy='most_frequent')
    raise ValueError(f'unknown model family {family}')


def run(data, out, families, smoke=False):
    if out.exists():
        raise FileExistsError(f'{out} already exists; choose a new --out to preserve experiment evidence')
    df, folds = load_training(data)
    out.mkdir(parents=True)
    modes = ['unigram'] if smoke else ['unigram', 'unigram+bigram']
    all_candidates = [c for mode in modes for c in candidates(mode, families, smoke)]
    config_map = {c['config_id']: c for c in all_candidates}
    rows = []
    with (out / 'oof_predictions.csv').open('w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=['config_id', 'model', 'fold', 'source_row', 'id', 'true', 'predicted'], lineterminator='\n')
        writer.writeheader()
        for mode in modes:
            for fold, held in folds.items():
                mask = df.id.isin(held)
                tr, va = df[~mask], df[mask]
                pp = Preprocessor(mode).fit(tr)
                Xtr, Xva = pp.transform(tr), pp.transform(va)
                if (Xtr < 0).any() or (Xva < 0).any():
                    raise ValueError('shared preprocessor must emit nonnegative features for Complement NB')
                pp_dir = out / 'preprocessors'
                pp_dir.mkdir(exist_ok=True)
                pp_path = pp_dir / f'{mode.replace("+", "_")}_fold{fold}.json'
                pp.save(pp_path)
                for candidate in [c for c in all_candidates if c['text_setting'] == mode]:
                    model = model_for(candidate)
                    start = time.perf_counter()
                    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=2):
                        warnings.simplefilter('always')
                        model.fit(Xtr, tr.label.to_numpy())
                        pred = model.predict(Xva)
                        train_accuracy = float(np.mean(model.predict(Xtr) == tr.label.to_numpy())) if candidate['model'] == 'random_forest' else None
                    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
                        raise RuntimeError(f'non-converged fit: {candidate["config_id"]}, fold {fold}')
                    record = {k: candidate[k] for k in ('config_id', 'model', 'text_setting')}
                    record.update(params=json.dumps(candidate['params'], sort_keys=True), fold=int(fold),
                                  n_train=len(tr), n_valid=len(va), n_features=Xtr.shape[1],
                                  n_iter=int(np.max(model.n_iter_)) if hasattr(model, 'n_iter_') else 0,
                                  seconds=round(time.perf_counter()-start, 6), converged=True,
                                  preprocessor_sha256=sha256(pp_path),
                                  warnings=' | '.join(sorted(set(str(w.message) for w in caught))))
                    if candidate['model'] == 'random_forest':
                        record.update(train_accuracy=train_accuracy,
                                      total_nodes=sum(tree.tree_.node_count for tree in model.estimators_),
                                      mean_tree_depth=float(np.mean([tree.get_depth() for tree in model.estimators_])))
                    record.update(metrics(va.label.to_numpy(), pred))
                    rows.append(record)
                    for source_row, person, true, predicted in zip(va.source_row, va.id, va.label, pred):
                        writer.writerow({'config_id': candidate['config_id'], 'model': candidate['model'],
                                         'fold': fold, 'source_row': source_row, 'id': person,
                                         'true': true, 'predicted': predicted})
                    fh.flush()
                pd.DataFrame(rows).to_csv(out / 'experiment_log.csv', index=False)
                print(f'{mode}, fold {fold}: {len(tr)} train/{len(va)} held-out rows; '
                      f'{Xtr.shape[1]} features; {len(rows)} fits complete', flush=True)
    log = pd.DataFrame(rows)
    group_cols = ['config_id', 'model', 'text_setting', 'params']
    aggregation = {'n_folds': ('fold', 'nunique'), 'n_features_mean': ('n_features', 'mean'),
                   'n_features_min': ('n_features', 'min'), 'n_features_max': ('n_features', 'max')}
    for metric in ['macro_f1', 'accuracy'] + [c for c in log if c.startswith(('precision_', 'recall_', 'f1_'))]:
        aggregation[metric+'_mean'] = (metric, 'mean')
        aggregation[metric+'_std'] = (metric, 'std')
    summary = log.groupby(group_cols).agg(**aggregation).reset_index()
    summary.to_csv(out / 'candidate_summary.csv', index=False)
    best = {family: config_map[select_candidate(s)['config_id']]
            for family, s in summary.groupby('model')}
    (out / 'selected_configs.json').write_text(json.dumps(best, indent=2)+'\n')
    source_paths = ['preprocess.py', 'folds.json'] + [f'splits/split_{s}_ids.txt' for s in ('train', 'val', 'test')]
    source_paths += ['evaluation/common.py', 'evaluation/run_experiments.py', 'softmax/tune_softmax.py', 'forest/tune_forest.py']
    metadata = {'created_utc': datetime.now(timezone.utc).isoformat(), 'python': platform.python_version(),
                'packages': {p: importlib.metadata.version(p) for p in ('numpy', 'pandas', 'scikit-learn', 'scipy', 'matplotlib')},
                'starting_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                'seed': SEED, 'data_path': str(data.resolve()), 'data_sha256': sha256(data),
                'source_sha256': {p: sha256(ROOT/p) for p in source_paths},
                'scope': '202 training respondents only; reserved validation/internal-test not evaluated',
                'protocol': 'five fixed respondent folds; fold-train preprocessing; macro-F1 selection; all fits converged',
                'selection': 'within .005 of family maximum macro-F1, higher accuracy, fewer mean features, config_id',
                'rf_status': 'Brandon Role 1 implementation via forest.tune_forest.make_model',
                'smoke': smoke, 'n_fits': len(log), 'n_candidates': len(summary)}
    (out / 'environment.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(summary[summary.config_id.isin([c['config_id'] for c in best.values()])]
          [['model', 'text_setting', 'params', 'macro_f1_mean', 'accuracy_mean']].to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, default=ROOT/'csc311_project_training_202609.csv')
    ap.add_argument('--out', type=Path, default=ROOT/'evaluation/results')
    ap.add_argument('--families', nargs='+', choices=['complement_nb', 'softmax', 'random_forest', 'knn', 'majority'],
                    default=['complement_nb', 'softmax', 'random_forest', 'knn', 'majority'])
    ap.add_argument('--smoke', action='store_true', help='one candidate per family; separate output required')
    args = ap.parse_args()
    run(args.data.resolve(), args.out.resolve(), args.families, args.smoke)


if __name__ == '__main__':
    main()
