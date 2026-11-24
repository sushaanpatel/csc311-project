"""Generate Role 4 report inserts from measured outputs, not hand-entered scores.

Run from root: python -m report.role4.build_sections
Then: cd report/role4 && tectonic -X compile role4_sections.tex
"""
import json
from pathlib import Path

import pandas as pd

from evaluation.common import ROOT

OUT = Path(__file__).resolve().parent
RESULTS = ROOT/'evaluation/results'


def latex(text):
    for old, new in [('&', r'\&'), ('%', r'\%'), ('_', r'\_')]:
        text = text.replace(old, new)
    return text


def main():
    families = pd.read_csv(RESULTS/'family_comparison.csv').set_index('model')
    per_class = pd.read_csv(RESULTS/'per_class_metrics.csv')
    rec = json.loads((RESULTS/'recommendation.json').read_text())
    if rec['model'] != 'random_forest':
        raise ValueError('the explanatory forest-specific prose must be reviewed if the recommendation changes')
    configs = json.loads((RESULTS/'selected_configs.json').read_text())
    expected = {
        'complement_nb': ('unigram+bigram', {'alpha': .1, 'norm': False}),
        'softmax': ('unigram', {'C': .1}),
        'random_forest': ('unigram', {'max_depth': None, 'min_samples_leaf': 1, 'n_estimators': 200})}
    for family, (mode, params) in expected.items():
        if configs[family]['text_setting'] != mode or configs[family]['params'] != params:
            raise ValueError(f'{family} configuration changed; review the explanatory prose before rebuilding')
    rf, nb, soft = (families.loc[m] for m in ['random_forest', 'complement_nb', 'softmax'])
    reproduction = pd.read_csv(RESULTS/'softmax_reproduction.csv')
    if len(reproduction) != 60 or reproduction[['macro_f1_difference', 'accuracy_difference']].abs().to_numpy().max() > 1e-12:
        raise ValueError('softmax reproduction changed; review the report prose before rebuilding')
    estimate = 100*rec['projected_accuracy']
    export = json.loads((ROOT/'complement_nb/artifacts/manifest.json').read_text())
    accuracy = lambda row: f'{100*row.accuracy_mean:.2f}%'
    summary = (
        'We compared L2-regularized softmax regression, Complement Naive Bayes and a 200-tree random forest, '
        'with majority-class and kNN baselines, using five respondent-grouped folds and fold-specific preprocessing. '
        f'The random forest is the current recommendation, with {accuracy(rf)} mean CV accuracy and '
        f'{rf.macro_f1_mean:.3f} macro-F1, compared with {accuracy(nb)} for Complement NB and {accuracy(soft)} for softmax. '
        'Its ability to combine nonlinear thresholds across survey features is a plausible advantage, although '
        'we did not isolate the cause through ablation. '
        f'We project {estimate:.1f}% accuracy on the hidden test, based on selected-candidate out-of-fold predictions; '
        'tuning optimism and differences between student and staff responses limit this estimate.'
    )
    methodology = (
        'We used the committed 202-person training split, containing 606 rows, and its five fixed respondent '
        'folds with seed 311. Each fold held out 40 or 41 respondents. All three responses from a respondent '
        'remained together. The 44 validation and 44 internal-test respondents were excluded from these experiments. '
        'For each fold and text setting, we fitted imputation, scaling bounds, categorical vocabulary and TF-IDF '
        'only on fold-train rows, then transformed held-out rows. Feature arrays were reused across candidates '
        'within that fold, with no cross-fold fitting.\n\n'
        'Complement NB used scikit-learn ComplementNB with norm=False and smoothing alpha in '
        '{0.001, 0.01, 0.1, 1, 10, 100}, crossed with unigram and unigram-plus-bigram text. The 12 candidates '
        'required 60 fits. CNB estimates complement feature counts directly, so it has no iterative optimizer, '
        'learning rate or early stopping. All input features were finite and nonnegative. The selected setting '
        f'was alpha=0.1 with bigrams; its export fitted on all 606 training rows has {export["n_features"]} features. '
        'NumPy inference multiplies X by the exported feature-score matrix transpose and takes argmax. '
        'It does not add multiclass priors. Labels match scikit-learn on every training row and normalized scores '
        'agree within 1e-11; these normalized scores are not claimed to be calibrated probabilities.\n\n'
        'For comparison, we re-ran the existing softmax grid of six C values crossed with the same two text '
        'settings; all 60 fold scores reproduce the existing softmax results. We used a RandomForestClassifier '
        'benchmark: 200 trees, maximum depth {4, 8, unlimited}, minimum leaf size {1, 5}, both text settings, '
        'bootstrap=True and max_features=sqrt, seed 311. This also used 12 candidates and 60 fits. '
        'The kNN baseline searched k in {1, 3, 5, 7, 11, 15, 21, 31}, with uniform voting and Euclidean distance, '
        'under both text settings. The majority baseline always predicted the most frequent fold-train class.\n\n'
        'We logged accuracy, macro-F1, per-class precision/recall/F1, confusion counts and held-out predictions '
        'for every fit. Macro-F1 gives each sport equal importance; accuracy matches the prediction grading '
        'criterion. Within each family, candidates within 0.005 of the maximum mean macro-F1 were ranked by '
        'higher accuracy, then fewer mean features, then a deterministic configuration ID. This extends the '
        'existing softmax tie policy to all families. The family recommendation uses the highest selected '
        'mean macro-F1. The selected CNB alpha and softmax C are interior to the search; the forest uses '
        'unlimited depth and the smallest valid leaf size. Equal candidate counts do not imply equal compute. '
        'Paired fold differences are reported descriptively because overlapping training folds are dependent.'
    )
    slices = pd.read_csv(RESULTS/'error_slices.csv').set_index('slice')
    recall = per_class[per_class.model == 'random_forest'].set_index('class')
    cm = pd.read_csv(RESULTS/'random_forest_confusion.csv', index_col=0)
    correct = int(sum(cm.loc[c, c] for c in cm.index))
    count = int(cm.to_numpy().sum())
    soccer_errors = int(cm.loc['Soccer'].sum()-cm.loc['Soccer', 'Soccer'])
    paired = pd.read_csv(RESULTS/'paired_fold_differences.csv')
    diff_sd = float(paired[(paired.a == 'complement_nb') & (paired.b == 'random_forest')].sd_difference.iloc[0])*100
    comparison = (
        f'The reference forest leads by {100*(rf.macro_f1_mean-nb.macro_f1_mean):.2f} macro-F1 percentage points '
        f'over CNB and {100*(rf.macro_f1_mean-soft.macro_f1_mean):.2f} over softmax. '
        f'The paired forest-minus-CNB differences have SD {diff_sd:.2f} points, so these folds do not establish '
        'a decisive superiority claim. The reference forest is the recommended candidate, pending team freeze '
        'and integration into pred.py. Its selected settings are unigram text, 200 trees, unlimited depth '
        'and minimum leaf size 1.'
    )
    error = (
        f'The forest correctly classified {correct} of {count} out-of-fold rows. Soccer had the lowest recall, '
        f'{100*recall.loc["Soccer", "recall"]:.1f}%, compared with '
        f'{100*recall.loc["Baseball", "recall"]:.1f}% for Baseball and '
        f'{100*recall.loc["Basketball", "recall"]:.1f}% for Basketball. '
        f'Of the {soccer_errors} Soccer errors, {int(cm.loc["Soccer", "Baseball"])} were predicted as Baseball '
        f'and {int(cm.loc["Soccer", "Basketball"])} as Basketball. '
        f'Accuracy was {100*slices.loc["song present", "accuracy"]:.1f}% on the '
        f'{int(slices.loc["song present", "rows"])} rows with a song answer and '
        f'{100*slices.loc["song missing", "accuracy"]:.1f}% on the '
        f'{int(slices.loc["song missing", "rows"])} rows missing one. '
        'This post-hoc association is not evidence that missingness causes errors; it can be confounded by class '
        'and respondent differences. No features or settings were changed after examining these errors.'
    )
    projection = (
        f'Our single-number projected hidden-test accuracy is {estimate:.1f}%, the pooled grouped out-of-fold '
        f'accuracy of the selected forest, consistent with its {100*rf.accuracy_mean:.2f}% mean fold accuracy '
        f'and {100*rf.accuracy_std:.2f}-point fold SD. This is a development estimate, not an untouched test '
        'measurement: tuning used the same folds, and hidden responses from TAs/instructors may differ from '
        'student responses. Reserved validation and internal test remain unevaluated until the team freezes '
        'its final model and deployment implementation.'
    )
    names = {'random_forest': 'Random forest reference', 'complement_nb': 'Complement NB',
             'softmax': 'Softmax', 'knn': 'kNN baseline', 'majority': 'Majority baseline'}
    md_table = '| Model | Text | Accuracy, mean +/- SD | Macro-F1, mean +/- SD |\n|---|---|---:|---:|\n'
    tex_rows = []
    for family, row in families.iterrows():
        mode = 'uni+bi' if '+' in row.text_setting else 'uni'
        md_table += f'| {names[family]} | {mode} | {100*row.accuracy_mean:.2f} +/- {100*row.accuracy_std:.2f}% | {row.macro_f1_mean:.3f} +/- {row.macro_f1_std:.3f} |\n'
        tex_rows.append(latex(names[family])+f' & {mode} & '+
                        f'${100*row.accuracy_mean:.2f}\\pm{100*row.accuracy_std:.2f}\\%$ & '+
                        f'${row.macro_f1_mean:.3f}\\pm{row.macro_f1_std:.3f}$ \\\\')
    class_md = '| Model | Class | Precision | Recall | F1 |\n|---|---|---:|---:|---:|\n'
    class_tex_rows = []
    short_names = {'random_forest': 'Forest ref.', 'complement_nb': 'CNB', 'softmax': 'Softmax',
                   'knn': 'kNN', 'majority': 'Majority'}
    for family in families.index:
        cells = []
        for c in ['Baseball', 'Basketball', 'Soccer']:
            row = per_class[(per_class.model == family) & (per_class['class'] == c)].iloc[0]
            cells.append('/'.join(f'{row[m]:.2f}' for m in ['precision', 'recall', 'f1']))
            class_md += f'| {names[family]} | {c} | {row.precision:.3f} | {row.recall:.3f} | {row.f1:.3f} |\n'
        class_tex_rows.append(short_names[family]+' & '+' & '.join(cells)+r' \\')
    results = comparison+'\n\n'+md_table+'\nSD describes fold variation, not confidence intervals.\n\n'+class_md+'\n'+error+'\n\n'+projection
    (OUT/'executive_summary.md').write_text(summary+'\n')
    (OUT/'methodology_cnb_evaluation.md').write_text(methodology+'\n')
    (OUT/'results.md').write_text(results+'\n')
    (OUT/'error_analysis.md').write_text(error+'\n\nFull per-class metrics, mistake rows and missing-song slices are in evaluation/results/. No raw respondent text is included.\n')
    contribution = (
        'Muhammad Bassam Sayed implemented and tuned Complement NB, exported its NumPy inference, and built '
        'the shared grouped evaluation harness, baselines, comparison plots and Results/Executive Summary drafts. '
        'He also ran a reference forest benchmark because no Role 1 forest implementation was present at the '
        'starting commit. Learning reflection for Muhammad to personalize: explain what you learned about '
        'leakage-safe preprocessing, fair tuning or exporting inference without scikit-learn.'
    )
    (OUT/'contribution_draft.md').write_text(contribution+'\n')
    (OUT/'executive_summary.tex').write_text(latex(summary)+'\n')
    (OUT/'methodology_cnb_evaluation.tex').write_text(latex(methodology).replace('\n\n', '\n\\par\n')+'\n')
    tex_results = latex(comparison)+r'''
\begin{center}\small
\begin{tabular}{lccc}\toprule
Model & Text & Accuracy & Macro-F1\\\midrule
'''+ '\n'.join(tex_rows)+r'''
\bottomrule\end{tabular}
\end{center}
{\footnotesize Mean $\pm$ fold SD. Five fixed grouped folds; SD is not a confidence interval.}
\par\medskip
'''+latex(error)+r'''
\par\smallskip
\begin{minipage}[c]{.56\linewidth}\scriptsize
Pooled out-of-fold precision/recall/F1, in that order.\\[3pt]
\begin{tabular}{lccc}\toprule
Model & Baseball & Basketball & Soccer\\\midrule
'''+ '\n'.join(class_tex_rows)+r'''
\bottomrule\end{tabular}
\end{minipage}\hfill
\begin{minipage}[c]{.42\linewidth}
\includegraphics[width=\linewidth]{../../evaluation/figures/recommended_confusion.png}
\end{minipage}
\par\medskip
'''+latex(projection)+'\n'
    (OUT/'results.tex').write_text(tex_results)
    doc = r'''\documentclass[10pt,letterpaper]{article}
\usepackage[margin=.68in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern,booktabs,graphicx,xcolor,hyperref}
\definecolor{navy}{HTML}{18384B}
\hypersetup{colorlinks=true,urlcolor=navy}
\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}
\begin{document}
{\Large\bfseries\color{navy}Role 4: report sections}\hfill November 24, 2026
\par{\small Working draft. Not the complete team report. Forest is a recommendation pending integration.}
\section*{Executive Summary}
\input{executive_summary.tex}
\section*{Methodology insert: Complement NB and evaluation}
{\small\input{methodology_cnb_evaluation.tex}}
\newpage
{\Large\bfseries\color{navy}Results}\hfill Role 4 draft
\par{\small Integrate after team freeze; final choice must match the submitted prediction script.}
\input{results.tex}
\end{document}
'''
    (OUT/'role4_sections.tex').write_text(doc)
    print('Generated Executive Summary, Results, methodology, error analysis and contribution draft.')


if __name__ == '__main__':
    main()
