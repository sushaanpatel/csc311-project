"""Replace the old reference forest with a verified run of Brandon's exact factory.

First: python -m evaluation.run_experiments --families random_forest --out evaluation/forest-rerun
Then:  python -m evaluation.reconcile_forest --rerun evaluation/forest-rerun
The teammate's original forest files remain unchanged. Reserved splits stay excluded.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from evaluation.common import ROOT, experiment_data, sha256


def reconcile(rerun, results):
    if (results/'forest_reconciliation.json').exists():
        raise FileExistsError('forest already reconciled; preserve evidence and choose fresh result directories')
    old_env = json.loads((results/'environment.json').read_text())
    new_env = json.loads((rerun/'environment.json').read_text())
    if old_env['data_sha256'] != new_env['data_sha256']:
        raise ValueError('forest rerun used a different dataset')
    for p in ['preprocess.py', 'folds.json', 'splits/split_train_ids.txt']:
        if old_env['source_sha256'][p] != new_env['source_sha256'][p]:
            raise ValueError('forest preprocessing or respondent folds changed')
    experiment_data(rerun)
    forest = pd.read_csv(rerun/'experiment_log.csv')
    pred = pd.read_csv(rerun/'oof_predictions.csv')
    if len(forest) != 60 or set(forest.model) != {'random_forest'} or len(pred) != 12*606:
        raise ValueError('expected complete 12-candidate/60-fit forest rerun')
    original = pd.read_csv(ROOT/'forest/results/forest_folds.csv', keep_default_na=False)
    reproduction = []
    for row in forest.itertuples():
        p = json.loads(row.params)
        depth = 'None' if p['max_depth'] is None else str(p['max_depth'])
        match = original[(original.text_setting == row.text_setting) &
                         (original.max_depth == depth) &
                         (original.min_samples_leaf == p['min_samples_leaf']) & (original.fold == row.fold)]
        if len(match) != 1:
            raise ValueError('candidate grid does not align with Brandon forest log')
        source = match.iloc[0]
        reproduction.append({'text_setting': row.text_setting, 'max_depth': depth,
                             'min_samples_leaf': p['min_samples_leaf'], 'fold': row.fold,
                             'original_macro_f1': source.macro_f1, 'rerun_macro_f1': row.macro_f1,
                             'macro_f1_difference': row.macro_f1-source.macro_f1,
                             'accuracy_difference': row.accuracy-source.accuracy})
    selected = json.loads((rerun/'selected_configs.json').read_text())['random_forest']
    source_config = json.loads((ROOT/'forest/results/forest_best_config.json').read_text())
    if (selected['text_setting'] != source_config['text_mode'] or
        any(selected['params'][k] != source_config[k] for k in ['max_depth', 'min_samples_leaf'])):
        raise ValueError('local selected configuration differs; review rather than silently change model')
    # Compute all replacements before writing any canonical file.
    replacements = {}
    for filename in ['experiment_log.csv', 'oof_predictions.csv', 'candidate_summary.csv']:
        old = pd.read_csv(results/filename)
        new = pd.read_csv(rerun/filename)
        replacements[filename] = pd.concat([old[old.model != 'random_forest'], new], ignore_index=True)
    configs = json.loads((results/'selected_configs.json').read_text())
    configs['random_forest'] = selected
    provenance = {'reconciled_utc': datetime.now(timezone.utc).isoformat(),
                  'implementation': 'forest.tune_forest.make_model', 'owner': 'Brandon Kochnari, Role 1',
                  'source_branch_commit': 'e12eeb2', 'rerun_directory': str(rerun.relative_to(ROOT)),
                  'source_files_sha256': {p: sha256(ROOT/p) for p in [
                      'forest/tune_forest.py', 'forest/results/forest_folds.csv',
                      'forest/results/forest_best_config.json', 'forest/figures/forest_depth_curve.png']},
                  'original_selected_mean_macro_f1': source_config['macro_f1_mean'],
                  'original_selected_mean_accuracy': source_config['accuracy_mean'],
                  'rerun_selected_mean_macro_f1': float(pd.read_csv(rerun/'candidate_summary.csv').set_index('config_id').loc[selected['config_id'], 'macro_f1_mean']),
                  'differing_fold_metrics': int(sum(abs(r['macro_f1_difference']) > 1e-12 or abs(r['accuracy_difference']) > 1e-12 for r in reproduction)),
                  'max_abs_fold_macro_f1_difference': float(max(abs(r['macro_f1_difference']) for r in reproduction)),
                  'policy': 'Current tables/confusions/estimate use one common-harness run of the teammate factory. Original teammate plot is labelled as original-run evidence; no synthetic OOF predictions.',
                  'holdout_scope': 'training respondent folds only; validation/internal test untouched'}
    (results/'original_experiment_environment.json').write_text(json.dumps(old_env, indent=2)+'\n')
    for filename, frame in replacements.items():
        frame.to_csv(results/filename, index=False)
    pd.DataFrame(reproduction).to_csv(results/'forest_reproduction.csv', index=False)
    (results/'selected_configs.json').write_text(json.dumps(configs, indent=2)+'\n')
    (results/'forest_reconciliation.json').write_text(json.dumps(provenance, indent=2)+'\n')
    old_env['rf_status'] = 'Brandon Role 1 factory; 60 forest fits replaced by verified rerun; see forest_reconciliation.json'
    old_env['forest_rerun_environment'] = new_env
    (results/'environment.json').write_text(json.dumps(old_env, indent=2)+'\n')
    print(json.dumps(provenance, indent=2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rerun', type=Path, required=True)
    ap.add_argument('--results', type=Path, default=ROOT/'evaluation/results')
    args = ap.parse_args()
    reconcile(args.rerun.resolve(), args.results.resolve())
