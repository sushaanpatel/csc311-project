# Muhammad's role four handoff

Prepared on November 24, 2026, from commit `596e735dd8bd63d012dcc30028f0df461e9ea5f3`. Publish and review this work on branch `role4-complement-nb-evaluation`. No merge into main or course submission has been performed.

## What is finished

- Complement NB: all 12 alpha/text candidates, 60 grouped fits. Selected alpha 0.1, unigram+bigram text, norm=False. Portable parameters and fitted preprocessor are in `complement_nb/artifacts/`. The model uses 1,441 features when fitted on all 606 training rows.
- Common evaluation: identical committed five folds, fold-train-only preprocessing, macro-F1, accuracy, classwise precision/recall/F1, confusions and out-of-fold predictions for every candidate. Existing split and fold files are unchanged.
- Baselines: majority class and kNN, with k in 1,3,5,7,11,15,21,31 under both text settings.
- Comparison: 12 candidates each for softmax, CNB and Brandon's random forest, with 265 fits in the current shared log including baselines. The forest was re-run through his exact `forest.tune_forest.make_model` factory and replaced the earlier reference entries. Every fit converged. All 60 softmax accuracy and macro-F1 values exactly reproduce the existing teammate logs.
- Plots: CNB/softmax/forest/kNN tuning curves, family comparison and recommended-model confusion, as individual PNG and PDF files in `evaluation/figures/`.
- Report inserts: Executive Summary, a one-page Results draft with both tables and a confusion matrix, CNB/evaluation Methodology, error analysis and a contribution draft. Editable Markdown and LaTeX, plus `role4_sections.pdf`.
- Verification: protocol and metric tests, synthetic and all-606-row CNB parity, missing/unseen input tests, CSVs without ID/label, empty input, and restricted-dependency inference. See `verification.md` for final results.

## Results to discuss with the team

| Selected model | Mean grouped-CV accuracy | Mean macro-F1 |
|---|---:|---:|
| Brandon's random forest, common-harness rerun | 92.09% | 0.9209 |
| Complement NB | 91.11% | 0.9111 |
| Softmax | 90.61% | 0.9060 |
| kNN baseline | 86.14% | 0.8593 |
| Majority baseline | 33.33% | 0.1667 |

These are development CV scores after tuning, not independent test scores. The forest lead over CNB is about 0.98 macro-F1 percentage points; paired fold differences have SD 2.96 points, so do not claim decisive superiority. Pooled forest OOF accuracy is 558/606, giving the report's single-number projection of 92.1%. The projection may be optimistic because the same folds selected hyperparameters. Staff-authored hidden responses can also differ from student responses.

The earlier Role 4 reference forest has been superseded by Brandon's actual implementation from the `random-forest` branch at `e12eeb2`, merged into this Role 4 branch with his commits intact. His original logs and artifacts are unchanged. His selected original score is macro-F1 0.92258 and mean accuracy 92.256%; the common-harness rerun gives 0.92093 and 92.089%. Exactly 59 of the 60 candidate/fold metric records match. One selected-model fold has one fewer correct prediction locally; its cause is not established. No OOF labels were invented to match the original score. All current tables, confusions and the projected accuracy use the one verified common-harness run of his factory. The original tuning image is included verbatim in LaTeX and clearly captioned as original-run evidence. Both runs select unigram, unlimited depth, leaf 1 and 200 trees.

Reconciliation evidence: `evaluation/results/forest_reconciliation.json`, `forest_reproduction.csv` and the complete 60-fit rerun under `evaluation/forest-rerun/`.

## What the team still needs to do

1. Confirm the final freeze of the feature/preprocessing specification. Brandon's forest is selected for prediction integration, as requested in his handoff.
2. Role 2 must integrate Brandon's exported forest into the actual submission `pred.py`. His exporter and NumPy inference are now present under `forest/`, with `tools/check_pred.py` for verification. The CNB export remains an alternative. A final root `pred.py` is still not present.
3. Reuse the exact tested preprocessing. If Role 2 changes features, parsing, IDF, scaling or column order, regenerate all affected CV comparisons and artifacts before reusing these numbers. The current shared preprocessor is explicitly provisional.
4. After freeze, use the reserved validation/internal-test splits under the agreed plan. They remain unevaluated here. Record the sequence and do not tune on the internal test. If refitting on all respondents for deployment, do not call that model's internal-test performance an independent evaluation.
5. Integrate the other authors' Data Exploration, Methodology and Contributions. Add the group number, personalize learning reflections, references and AI-assistance disclosure. Correct current assignments are Role 1 Brandon Kochnari, Role 2 Khizar Maraj, Role 3 Sushaan Vipul Patel, and Role 4 Muhammad Bassam Sayed. This supersedes the earlier historical mapping, which had Brandon and Sushaan reversed. Brandon's contribution draft is in `report/role1/contributions.tex`.
6. Update the final report to name exactly the model in the submitted prediction script. The current two-page PDF contains Role 4 sections only, not the full `report.pdf`.

## Files for Role 2

- `complement_nb/artifacts/cnb_params.npz`: feature-score matrix, class strings and single-class prior fallback, no pickle.
- `complement_nb/artifacts/preprocessor.json`: fixed CNB bigram feature order and fitted preprocessing.
- `complement_nb/artifacts/manifest.json`: selected configuration, dimensions, hashes and fit scope.
- `complement_nb/cnb_np.py`: `load_params`, `predict_np`, `predict_proba_np`; only numpy imports.
- `complement_nb/pred_candidate.py`: example CSV `predict_all` wrapper. It is a candidate for integration, not the team's final `pred.py`.

For multiclass Complement NB, predict by `argmax(X @ feature_scores.T)`. Do not add softmax weights or Bernoulli absent-word factors. The fitted features must be finite and nonnegative. Feature-score normalization matches sklearn but is not a calibrated confidence guarantee.

## Reproduction

Use a Python environment compatible with the pinned packages, tested with Python 3.12.14. Raw training data is deliberately excluded from the archive. Put the official CSV at repository root under `csc311_project_training_202609.csv`, or use `--data /absolute/path.csv`.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-role4-lock.txt
.venv/bin/python -m pytest tests softmax/tests -q
```

The included results preserve the original run. New experiments refuse to overwrite a directory:

```sh
.venv/bin/python -m evaluation.run_experiments --out evaluation/results-new
.venv/bin/python -m evaluation.summarize --results evaluation/results-new
.venv/bin/python -m complement_nb.export_cnb --configs evaluation/results-new/selected_configs.json --out complement_nb/artifacts-new
```

If the CSV moved, pass `--data /new/path.csv` to summarization. Its bytes must match the recorded SHA-256; a reordered dataset requires its own fresh experiment run. The report builder uses the canonical `evaluation/results/` and `complement_nb/artifacts/` paths and refuses changed forest/reproduction assumptions without a prose review.

```sh
.venv/bin/python -m report.role4.build_sections
cd report/role4
tectonic -X compile role4_sections.tex
```

Figure filenames and table labels identify pooled OOF versus mean-fold metrics. Confusion matrices use true rows and predicted columns, always in Baseball, Basketball, Soccer order. The complete log is `evaluation/results/experiment_log.csv`; every candidate's OOF rows are in `oof_predictions.csv`; selected settings and provenance are in JSON beside them.

To reproduce the forest-only reconciliation separately, run `python -m evaluation.run_experiments --families random_forest --out evaluation/forest-rerun-new`. The one-time reconciliation script checks data/fold/preprocessor identity before replacing reference entries and refuses to overwrite an existing reconciliation record. Do not manually substitute original fold means into local OOF predictions.

## Sources and assistance

Requirements were checked against the supplied project instructions, both report templates, the survey, roles Markdown, baseline and prediction examples. Their template's Results rubric requires comparisons, error analysis and one projected accuracy number; it does not make development CV an unbiased hidden-test guarantee.

Algorithm reference: [scikit-learn ComplementNB documentation](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.ComplementNB.html), consulted November 24, 2026. Training/inference behavior was also checked against the installed 1.9.1 source. Existing preprocessor and softmax implementations are retained, with their authorship unchanged. AI assisted this Role 4 implementation, experiments, tests and draft prose. Muhammad and the team should review and disclose that assistance under course expectations.
