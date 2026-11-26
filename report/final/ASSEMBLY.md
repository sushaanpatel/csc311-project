# Final report assembly

Group 65395. Authors: Brandon Kochnari, Sushaan Vipul Patel, Khizar Maraj and Muhammad Bassam Sayed.

The combined report is `report.pdf` in this folder. Its editable entry point is `report.tex`; the remaining TeX files contain the sections and generated tables.

## Source contributions

- Sushaan's softmax work, merged into main at `596e735`.
- Muhammad's CNB, common evaluation, baselines and report inserts on the rewritten Role 4 history at `c91e60f`.
- Brandon's Role 1 sections checked against `random-forest` at `4bc6302`. The completed contribution statements and report-wide clarity fixes are retained in the assembly.
- Khizar's reviewed preprocessing and prediction integration at `dca9831`.

The `final-report-assembly` branch integrates these contributions. Main has not been merged or submitted; model artifacts and experiment outputs are unchanged. Merge resolutions retain Khizar's corrected package import checker, combine ignore rules, and preserve both handoffs in the README.

## Report evidence

The report's tables, error analysis and 92.1% projected accuracy all use the common comparison under `evaluation/results`. They are not measurements on an independent test set. Brandon's original forest tuning image remains unchanged and is explicitly labelled as original-run evidence. The common rerun differs in one of 60 candidate-fold results by one correct prediction; both searches select the same configuration. The deployed artifact remains Brandon's original selected forest.

No validation or internal-test performance was measured. No model or stored artifact was regenerated for this assembly. Updated header handling preserves every saved fold preprocessor's fitted parameters and the exported forest's feature matrix.

## Rebuild

From the repository root, using the training environment:

```sh
python -m report.final.build_report
cd report/final
tectonic -X compile report.tex --keep-intermediates --keep-logs
```

The builder checks selected configurations, grid completeness, class supports, convergence, confusion counts and the estimate against the saved evidence. It does not load survey responses or train models. Build dependencies are pandas, NumPy, Matplotlib and Tectonic. The supplied source archive preserves relative paths to the two exploration figures and original forest image.

## Contribution statements

All four contribution and learning statements are included, with wording supplied or approved by the named contributors and edited for clarity and consistency. Sushaan's takeaway distinguishes reduced dependence on one split from the optimism that remains when the same folds select hyperparameters. Each bullet has at most three sentences.

## Submission boundaries

The course's report assignment requires `report.pdf` and `code.zip`. The prediction assignment is separate and needs the six runtime files listed below, with their directory structure preserved:

```text
pred.py
preprocess.py
forest/__init__.py
forest/forest_np.py
forest/artifacts/forest_params.npz
forest/artifacts/forest_params_preprocessor.json
```

The development archive is not the restricted prediction submission. It includes training and analysis code that imports scikit-learn and Matplotlib. Do not upload the entire development repository as the prediction package. Raw survey data are excluded from the archives.

The assembled work is on `final-report-assembly`. Publication of this branch does not submit anything to MarkUs or merge the project into main.
