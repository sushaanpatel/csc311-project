"""Protocol boundaries, metrics and CNB export parity independent of the dataset."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.naive_bayes import ComplementNB

from complement_nb.cnb_np import load_params, predict_np, predict_proba_np
from complement_nb.export_cnb import export_model
from evaluation.common import CLASSES, ROOT, experiment_data, metrics, select_candidate, sha256, validate_folds
from evaluation.run_experiments import candidates, model_for


@pytest.mark.parametrize('norm', [False, True])
def test_cnb_export_matches_sklearn(tmp_path, norm):
    rng = np.random.default_rng(311)
    X = rng.random((30, 7))
    X[X < .5] = 0
    y = np.array(CLASSES*10)
    model = ComplementNB(alpha=.1, norm=norm).fit(X, y)
    path = tmp_path/'params.npz'
    export_model(model, path)
    params = load_params(path)
    for features in [X, np.zeros((3, 7)), rng.random((5, 7)), np.empty((0, 7))]:
        actual = predict_np(params, features)
        assert actual.shape == (len(features),)
        if len(features):
            np.testing.assert_array_equal(actual, model.predict(features))
            np.testing.assert_allclose(features @ params['feature_scores'].T,
                                       model._joint_log_likelihood(features), atol=1e-12)
            np.testing.assert_allclose(predict_proba_np(params, features), model.predict_proba(features), atol=1e-12)
    assert list(params['classes']) == CLASSES


@pytest.mark.parametrize('bad', [np.array([[-1., 0.]]), np.array([[np.nan, 0.]]),
                                 np.array([[np.inf, 0.]]), np.array([1., 2.]), np.ones((1, 3))])
def test_cnb_rejects_bad_features(bad):
    with pytest.raises(ValueError):
        predict_np({'classes': CLASSES, 'feature_scores': np.ones((3, 2))}, bad)


def test_fold_boundaries():
    folds = {str(i): [i] for i in range(5)}
    validate_folds(folds, range(5), [5], [6])
    for bad, tr, va, te in [(dict(folds, **{'4': [3]}), range(5), [5], [6]),
                            (folds, range(5), [4], [6]),
                            (dict(folds, **{'4': []}), range(5), [5], [6]),
                            ({'0': [0, 1, 2, 3, 4]}, range(5), [5], [6])]:
        with pytest.raises(ValueError):
            validate_folds(bad, tr, va, te)


def test_metrics_majority_and_orientation():
    y = CLASSES*2
    result = metrics(y, ['Baseball']*6)
    assert result['accuracy'] == pytest.approx(1/3)
    assert result['macro_f1'] == pytest.approx(1/6)
    assert result['precision_baseball'] == pytest.approx(1/3)
    assert result['recall_baseball'] == 1
    assert result['recall_soccer'] == 0
    assert result['cm_Soccer_Baseball'] == 2


def test_summary_requires_exact_experiment_csv(tmp_path):
    original = tmp_path/'original.csv'
    reordered = tmp_path/'reordered.csv'
    pd.DataFrame({'id': [1, 2], 'song': ['missing', 'song']}).to_csv(original, index=False)
    pd.read_csv(original).iloc[::-1].to_csv(reordered, index=False)
    results = tmp_path/'results'
    results.mkdir()
    (results/'environment.json').write_text(json.dumps({'data_path': str(original), 'data_sha256': sha256(original)}))
    assert experiment_data(results) == original
    with pytest.raises(ValueError, match='hash differs'):
        experiment_data(results, reordered)
    # A moved but byte-identical CSV is accepted without the original file.
    relocated = tmp_path/'relocated.csv'
    relocated.write_bytes(original.read_bytes())
    original.unlink()
    assert experiment_data(results, relocated) == relocated


def test_all_family_grids_have_equal_candidate_budget():
    grid = [c for mode in ['unigram', 'unigram+bigram'] for c in candidates(
        mode, ['complement_nb', 'softmax', 'random_forest', 'knn', 'majority'])]
    for model in ['complement_nb', 'softmax', 'random_forest']:
        assert sum(c['model'] == model for c in grid) == 12
    assert len({c['config_id'] for c in grid}) == len(grid)


def test_harness_uses_teammate_forest_factory(monkeypatch):
    import evaluation.run_experiments as runner
    seen = []
    sentinel = object()
    def factory(depth, leaf):
        seen.append((depth, leaf))
        return sentinel
    monkeypatch.setattr(runner, 'make_forest_model', factory)
    candidate = {'model': 'random_forest', 'params': {'max_depth': None, 'min_samples_leaf': 1, 'n_estimators': 200}}
    assert model_for(candidate) is sentinel
    assert seen == [(None, 1)]


def test_original_forest_export_matches_reference_labels():
    from forest.forest_np import load_params as load_forest, predict_np as forest_predict
    from preprocess import Preprocessor
    from evaluation.common import load_training
    df, _ = load_training()
    pp = Preprocessor().load(ROOT/'forest/artifacts/forest_params_preprocessor.json')
    params = load_forest(ROOT/'forest/artifacts/forest_params.npz')
    expected = pd.read_csv(ROOT/'forest/artifacts/forest_reference.csv')
    assert expected.row.tolist() == df.source_row.tolist()
    np.testing.assert_array_equal(forest_predict(params, pp.transform(df)), expected.expected.to_numpy())


def test_report_rejects_changed_forest_reproduction_claims():
    from report.role4.build_sections import validate_forest_reproduction
    r = ROOT/'evaluation/results'
    reproduction = pd.read_csv(r/'forest_reproduction.csv', keep_default_na=False)
    log = pd.read_csv(r/'experiment_log.csv')
    selected_id = json.loads((r/'selected_configs.json').read_text())['random_forest']['config_id']
    validate_forest_reproduction(reproduction, log, selected_id)
    changed = reproduction.index[reproduction.accuracy_difference.abs() > 1e-12][0]
    larger = reproduction.copy()
    larger.loc[changed, 'accuracy_difference'] *= 2
    with pytest.raises(ValueError, match='correct-count'):
        validate_forest_reproduction(larger, log, selected_id)
    more = reproduction.copy()
    extra = reproduction.index.difference([changed])[0]
    more.loc[extra, 'macro_f1_difference'] = .1
    with pytest.raises(ValueError, match='pattern changed'):
        validate_forest_reproduction(more, log, selected_id)


def test_selection_uses_declared_tie_policy():
    df = pd.DataFrame([
        {'config_id': 'max-f1', 'macro_f1_mean': .91, 'accuracy_mean': .90, 'n_features_mean': 100, 'n_folds': 5},
        {'config_id': 'near-high-accuracy', 'macro_f1_mean': .908, 'accuracy_mean': .912, 'n_features_mean': 200, 'n_folds': 5},
        {'config_id': 'outside-window', 'macro_f1_mean': .90, 'accuracy_mean': .99, 'n_features_mean': 50, 'n_folds': 5}])
    assert select_candidate(df)['config_id'] == 'near-high-accuracy'
    df.loc[0, 'n_folds'] = 4
    with pytest.raises(ValueError):
        select_candidate(df)


def test_real_artifacts_and_edge_cases(tmp_path):
    artifacts = ROOT/'complement_nb/artifacts'
    if not artifacts.exists():
        pytest.skip('run full experiments and export first')
    from complement_nb.pred_candidate import predict_all
    from evaluation.common import load_training
    from preprocess import Preprocessor, TEXT_FIELDS
    df, _ = load_training()
    pp = Preprocessor().load(artifacts/'preprocessor.json')
    params = load_params(artifacts/'cnb_params.npz')
    cfg = json.loads((artifacts/'manifest.json').read_text())['config']
    reference = ComplementNB(**cfg['params']).fit(pp.transform(df), df.label.to_numpy())
    blank = df.iloc[:3].copy()
    blank[TEXT_FIELDS] = np.nan
    blank['pay'] = 'unparseable'
    unseen = df.iloc[:3].copy()
    unseen[TEXT_FIELDS] = 'zxqv qqqqnewword'
    unseen['music'] = 'Unseen genre'
    for frame in (df, blank, unseen):
        X = pp.transform(frame)
        np.testing.assert_array_equal(predict_np(params, X), reference.predict(X))
        np.testing.assert_allclose(predict_proba_np(params, X), reference.predict_proba(X), atol=1e-11)
    # CSV contract and full headers work without ID/label, including reordered columns.
    headers = json.loads((artifacts/'manifest.json').read_text())['training_headers']
    from preprocess import COLUMN_NAMES
    frame = blank.drop(columns=['id', 'label', 'source_row']).rename(columns=dict(zip(COLUMN_NAMES, headers)))
    frame = frame[frame.columns[::-1]]
    path = tmp_path/'unlabelled.csv'
    frame.to_csv(path, index=False)
    assert predict_all(path) == predict_np(params, pp.transform(blank)).tolist()
    frame.iloc[:0].to_csv(path, index=False)
    assert predict_all(path) == []


def test_inference_with_training_libraries_blocked(tmp_path):
    if not (ROOT/'complement_nb/artifacts').exists():
        pytest.skip('export artifacts first')
    # A fresh process refuses training/plotting imports, matching the prediction restriction.
    program = '''
import importlib.abc,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, path=None, target=None):
  if fullname.split('.')[0] in {'sklearn','scipy','matplotlib','pytest'}:
   raise ImportError('forbidden training dependency: '+fullname)
sys.meta_path.insert(0,Block())
from complement_nb.pred_candidate import predict_all
out=predict_all(sys.argv[1])
assert len(out)==60 and set(out)<={'Baseball','Basketball','Soccer'}
print('60-row restricted inference OK')
'''
    from evaluation.common import load_training
    df, _ = load_training()
    path = tmp_path/'sixty.csv'
    df.iloc[:60].drop(columns=['label', 'source_row']).to_csv(path, index=False)
    result = subprocess.run([sys.executable, '-c', program, str(path)], cwd=ROOT,
                            text=True, capture_output=True, timeout=60, check=True)
    assert 'restricted inference OK' in result.stdout
