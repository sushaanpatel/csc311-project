# Final report assembly

Group 65395. Authors: Brandon Kochnari, Sushaan Vipul Patel, Khizar Maraj and Muhammad Bassam Sayed.

The combined report is `report.pdf` in this folder. Its editable entry point is `report.tex`; the remaining TeX files contain the sections and generated tables.

## Source contributions

- Sushaan's softmax work, merged into main at `596e735`.
- Muhammad's CNB, common evaluation, baselines and report inserts at `0b29206`.
- Brandon's latest forest and report branch at `7cf711c`.
- Khizar's reviewed preprocessing and prediction integration at `dca9831`.

The `final-report-assembly` branch integrates these contributions without changing main or the source branches. Merge resolutions retain Khizar's corrected package import checker, combine ignore rules, and preserve both handoffs in the README.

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

## Contribution sentence awaiting Sushaan

Brandon's learning statement comes from his supplied draft. Muhammad authorized the statement based on our exam-study work. Khizar's contribution and learning statement now use his supplied wording, edited for clarity. Sushaan's short learning sentence remains a factual summary inferred from his recorded work, not a quotation or a claim that he supplied the reflection. Muhammad is obtaining his wording. Replace that sentence when received, keeping each bullet at no more than three sentences, and rebuild before submission.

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

The report and archives were prepared locally. This assembly does not submit anything to MarkUs, merge the GitHub PR, or push the assembly branch.
