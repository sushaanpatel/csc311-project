# Role four verification

Initial experiments were verified on November 24, 2026. The integrated checks below were updated on November 25 against the role description and report/prediction requirements.

## Experiments and evidence

- Five committed respondent folds partition all 202 training respondents. No reserved validation/internal-test respondent appears in any logged held-out prediction or fitted preprocessing set.
- 53 candidates, 265 fits, 32,118 held-out predictions. Every candidate has exactly one held-out prediction per training row. Every fold record's accuracy, macro-F1, per-class metrics and confusion counts was independently recomputed from its saved predictions and agreed to 1e-12.
- Three main families each received 12 candidates and 60 fits. All fits converged. Brandon's exact forest factory was re-run for 60 fits and replaced the old reference forest in the canonical log. Full grids, fold timings, dimensions, warnings and preprocessing hashes are in the shared log. Majority/kNN are explicitly baselines.
- All 60 re-run softmax fold accuracy and macro-F1 values exactly match the existing softmax log. Existing preprocessor, softmax files and split/fold manifests remain unchanged. The forest rerun matches 59/60 original candidate/fold metric records; one selected-model fold has one fewer correct prediction locally. This difference is recorded rather than concealed.
- Selected forest OOF accuracy is 558/606, 92.0792%. Report projection is 92.1%, explicitly a tuning-CV estimate, not an independent hidden-test measurement. Paired differences and missing-song error slices are labelled descriptive, not causal or significance evidence.

## Code and runtime

- `python -m pytest tests softmax/tests forest/tests -q`: 36 passed, no skips. The integration suite includes Brandon's forest parity test, checks that the common harness calls his factory, verifies his original export against its saved reference labels, and rejects stale reproduction claims before report generation.
- CNB synthetic tests cover both weight-normalization modes, scores, labels, normalized scores, zero vectors, empty input, export/load and invalid negative/non-finite/dimension inputs.
- Real-artifact tests cover every training row, missing text/pay, unseen words/options, full CSV headers in reordered columns, absent ID/label columns, and zero-row CSVs.
- A fresh process blocks sklearn/scipy/matplotlib imports and predicts 60 rows successfully. A separate bundled runtime without those libraries produced 60 predictions in 9.238 seconds including import startup, below the one-minute course limit. This is a local timing, not a guarantee for every machine.
- CNB parameters, preprocessing and manifest together occupy 71,732 bytes. Inference imports only standard libraries, numpy, pandas and the included local inference/preprocessor modules. No networking or pickle loading is required.
- Summarization verifies the input CSV's SHA-256 before using source-row positions. A regression test rejects a reordered file and accepts an identical relocated file after deleting the original.
- Original experiment source hashes are retained in `original_experiment_environment.json`; rerun provenance is in `forest_reconciliation.json` and the nested forest environment, with post-review hashes recorded separately. No configurations were changed after examining error slices.

## Two-axis code review

The code-review skill's Standards and Spec reviews used fresh read-only subagents and included uncommitted changes since starting commit 596e735.

- Standards found a custom-CSV summary join risk. It was fixed with recorded paths, explicit relocation support and hash validation; the focused recheck passed. A repeated five-family dispatch was noted as optional cleanup and retained because the current implementation is small and readable.
- Spec found missing per-class metrics in the report. The Results table now includes all 45 precision/recall/F1 values for the five selected models; the reviewer reconciled every displayed value with the CSV and passed the focused recheck.
- Forest integration review passed on both axes. The reviewer verified that canonical forest rows equal the exact-factory rerun, all nonforest records are preserved, original forest files are unchanged and current metrics reconcile. A further provenance guard now prevents the report from repeating its 59/60 and one-fewer-correct statements if the measured reproduction pattern changes. No remaining material review finding. The integrated forest-backed prediction entrypoint and fixed preprocessing have since passed the final assembly checks.

## Document checks

- Generated PDF has exactly two US-letter pages. Executive Summary is one paragraph under one-quarter page. The Results section occupies exactly one page.
- Both updated page renders were inspected after reconciliation. The PDF remains two US-letter pages, with Results on one page, no overfull/underfull warning, and no clipped or overlapping tables/figures. Brandon's source tuning PNG is retained byte-for-byte and included directly in LaTeX, with an explicit original-versus-rerun caption.
- The PDF identifies itself as supplementary Role 4 sections. The integrated root `pred.py` uses Brandon's selected forest; the complete eight-page report is under `report/final/` in the assembly branch.
- Raw training CSV and virtual environment are excluded from deliverable archives. No course submission has been performed.
