"""Generate comparison tables, OOF error analysis and figures from the shared log."""
import argparse
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation.common import CLASSES, ROOT, experiment_data, load_training, metrics
from preprocess import TEXT_FIELDS, is_missing_answer, normalise_text

NAMES = {'complement_nb': 'Complement NB', 'softmax': 'Softmax',
         'random_forest': 'Random forest*', 'knn': 'kNN baseline', 'majority': 'Majority baseline'}


def save_plot(fig, directory, name):
    fig.savefig(directory/(name+'.png'), dpi=180, bbox_inches='tight', facecolor='white')
    fig.savefig(directory/(name+'.pdf'), bbox_inches='tight', facecolor='white')
    plt.close(fig)


def summarize(results, data=None):
    data = experiment_data(results, data)
    summary = pd.read_csv(results/'candidate_summary.csv')
    log = pd.read_csv(results/'experiment_log.csv')
    predictions = pd.read_csv(results/'oof_predictions.csv')
    configs = json.loads((results/'selected_configs.json').read_text())
    selected = summary[summary.config_id.isin([c['config_id'] for c in configs.values()])].copy()
    selected = selected.sort_values('macro_f1_mean', ascending=False)
    selected.to_csv(results/'family_comparison.csv', index=False)
    figures = results.parent/'figures'
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})

    # Full tuning curves, including both text settings for every family.
    for family, parameter, title in [('complement_nb', 'alpha', 'Complement NB smoothing'),
                                      ('softmax', 'C', 'Softmax regularization'),
                                      ('knn', 'n_neighbors', 'kNN baseline')]:
        fig, ax = plt.subplots(figsize=(5.6, 3.4), layout='constrained')
        for mode, group in summary[summary.model == family].groupby('text_setting'):
            group = group.copy()
            group['x'] = group.params.map(lambda p: json.loads(p)[parameter])
            group = group.sort_values('x')
            ax.errorbar(group.x, group.macro_f1_mean, yerr=group.macro_f1_std,
                        marker='o', capsize=3, label=mode)
        if parameter != 'n_neighbors':
            ax.set_xscale('log')
        ax.set(xlabel=parameter, ylabel='Mean grouped-CV macro-F1', title=title+'\nError bars: fold SD, not confidence intervals')
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
        save_plot(fig, figures, family+'_tuning')
    rf = summary[summary.model == 'random_forest'].copy()
    rf['depth'] = rf.params.map(lambda p: json.loads(p)['max_depth'])
    rf['leaf'] = rf.params.map(lambda p: json.loads(p)['min_samples_leaf'])
    fig, ax = plt.subplots(figsize=(5.6, 3.4), layout='constrained')
    for (mode, leaf), group in rf.groupby(['text_setting', 'leaf']):
        group = group.assign(x=group.depth.map(lambda d: 2 if pd.isna(d) else {4: 0, 8: 1}[d])).sort_values('x')
        ax.plot(group.x, group.macro_f1_mean, marker='o', label=f'{mode}, min leaf={leaf}')
    ax.set(xticks=[0, 1, 2], xticklabels=['4', '8', 'Unlimited'], xlabel='Maximum depth',
           ylabel='Mean grouped-CV macro-F1', title='Random forest reference benchmark, 200 trees')
    ax.legend(fontsize=7)
    ax.grid(alpha=.2)
    save_plot(fig, figures, 'random_forest_tuning')

    fig, ax = plt.subplots(figsize=(6.5, 3.4), layout='constrained')
    x = np.arange(len(selected))
    for offset, metric, label in [(-.18, 'accuracy', 'Accuracy'), (.18, 'macro_f1', 'Macro-F1')]:
        ax.bar(x+offset, selected[metric+'_mean'], .34, yerr=selected[metric+'_std'], capsize=3, label=label)
    ax.set(xticks=x, xticklabels=[NAMES[m] for m in selected.model], ylim=(0, 1.05),
           ylabel='Grouped-CV score', title='Selected candidates on identical respondent folds\nError bars: fold SD; *Role 4 reference forest')
    ax.tick_params(axis='x', labelsize=8)
    ax.legend()
    save_plot(fig, figures, 'family_comparison')

    family_metrics, class_metrics, error_rows = [], [], []
    for row in selected.itertuples():
        oof = predictions[predictions.config_id == row.config_id].sort_values('source_row')
        if len(oof) != 606 or oof.source_row.nunique() != 606:
            raise ValueError('every training row must have exactly one held-out prediction per candidate')
        measured = metrics(oof.true, oof.predicted)
        family_metrics.append({'model': row.model, **measured})
        cm = np.array([[measured[f'cm_{a}_{b}'] for b in CLASSES] for a in CLASSES])
        pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(results/(row.model+'_confusion.csv'))
        for c in CLASSES:
            class_metrics.append({'model': row.model, 'class': c,
                                  **{m: measured[f'{m}_{c.lower()}'] for m in ('precision', 'recall', 'f1', 'support')}})
        for a, b in itertools.permutations(CLASSES, 2):
            error_rows.append({'model': row.model, 'true': a, 'predicted': b, 'count': measured[f'cm_{a}_{b}']})
    pd.DataFrame(family_metrics).to_csv(results/'pooled_oof_metrics.csv', index=False)
    pd.DataFrame(class_metrics).to_csv(results/'per_class_metrics.csv', index=False)
    pd.DataFrame(error_rows).sort_values(['model', 'count'], ascending=[True, False]).to_csv(results/'error_pairs.csv', index=False)

    # Correlated fold differences are descriptive, not a significance test.
    paired = []
    for a, b in itertools.combinations(['complement_nb', 'softmax', 'random_forest'], 2):
        aa = log[log.config_id == configs[a]['config_id']].set_index('fold')
        bb = log[log.config_id == configs[b]['config_id']].set_index('fold')
        diff = aa.macro_f1 - bb.macro_f1
        paired.append({'a': a, 'b': b, 'mean_macro_f1_difference': diff.mean(),
                       'sd_difference': diff.std(ddof=1),
                       **{f'fold_{k}_difference': v for k, v in diff.items()}})
    pd.DataFrame(paired).to_csv(results/'paired_fold_differences.csv', index=False)

    core = selected[selected.model.isin(['complement_nb', 'softmax', 'random_forest'])]
    winner = core.iloc[0]
    winner_oof = predictions[predictions.config_id == winner.config_id].copy()
    cm = pd.read_csv(results/(winner.model+'_confusion.csv'), index_col=0).to_numpy()
    fig, ax = plt.subplots(figsize=(4.5, 3.5), layout='constrained')
    im = ax.imshow(cm, cmap='Blues', vmin=0)
    ax.set(xticks=range(3), xticklabels=CLASSES, yticks=range(3), yticklabels=CLASSES,
           xlabel='Predicted class', ylabel='True class', title=NAMES[winner.model]+' selected-candidate OOF confusion')
    for i, j in itertools.product(range(3), repeat=2):
        ax.text(j, i, str(cm[i, j]), ha='center', va='center', color='white' if cm[i, j] > cm.max()/2 else 'black')
    fig.colorbar(im, ax=ax, label='Number of rows')
    save_plot(fig, figures, 'recommended_confusion')

    df, _ = load_training(data)
    # Post-hoc diagnostics only: no changes to features, search, or candidate selection.
    missing_song = df.song.map(lambda s: is_missing_answer('song', normalise_text(s)))
    joined = winner_oof.merge(pd.DataFrame({'source_row': df.source_row, 'song_missing': missing_song}),
                              on='source_row', validate='one_to_one')
    slices = []
    for status, group in joined.groupby('song_missing'):
        slices.append({'slice': 'song missing' if status else 'song present',
                       'rows': len(group), 'accuracy': (group.true == group.predicted).mean()})
    pd.DataFrame(slices).to_csv(results/'error_slices.csv', index=False)
    winner_oof[winner_oof.true != winner_oof.predicted].to_csv(results/'recommended_oof_errors.csv', index=False)

    # Verify rather than silently substitute teammates' existing softmax evidence.
    original = pd.read_csv(ROOT/'softmax/results/softmax_folds.csv')
    reproduction = []
    for row in log[log.model == 'softmax'].itertuples():
        C = json.loads(row.params)['C']
        old = original[(original.text_setting == row.text_setting) & (original.value == C) & (original.fold == row.fold)]
        if len(old) == 1:
            reproduction.append({'text_setting': row.text_setting, 'C': C, 'fold': row.fold,
                                 'macro_f1_difference': row.macro_f1-float(old.iloc[0].macro_f1),
                                 'accuracy_difference': row.accuracy-float(old.iloc[0].accuracy)})
    pd.DataFrame(reproduction).to_csv(results/'softmax_reproduction.csv', index=False)
    estimate = metrics(winner_oof.true, winner_oof.predicted)['accuracy']
    recommendation = {'model': winner.model, 'config_id': winner.config_id,
                      'config': configs[winner.model], 'projected_accuracy': estimate,
                      'estimate_basis': 'pooled selected-candidate grouped OOF accuracy, not independent test accuracy',
                      'mean_fold_accuracy': winner.accuracy_mean, 'fold_accuracy_sd': winner.accuracy_std,
                      'selection_caveat': 'same CV folds used for tuning; estimate can be optimistic',
                      'shift_caveat': 'hidden TA/instructor responses may differ from student training responses',
                      'status': 'recommendation only; team freeze, Role 1/2 integration, reserved evaluation pending',
                      'softmax_reproduction_max_abs_difference': max(
                          (abs(r['macro_f1_difference']) for r in reproduction), default=None)}
    (results/'recommendation.json').write_text(json.dumps(recommendation, indent=2)+'\n')
    print(json.dumps(recommendation, indent=2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', type=Path, default=ROOT/'evaluation/results')
    ap.add_argument('--data', type=Path, help='exact experiment CSV if relocated; SHA-256 must match')
    args = ap.parse_args()
    summarize(args.results, args.data)
