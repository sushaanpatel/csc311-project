# Role four verification

Verified November 24, 2026, against the role description and official report/prediction requirements.

## Experiments and evidence

- Five committed respondent folds partition all 202 training respondents. No reserved validation/internal-test respondent appears in any logged held-out prediction or fitted preprocessing set.
- 53 candidates, 265 fits, 32,118 held-out predictions. Every candidate has exactly one held-out prediction per training row. Every fold record's accuracy, macro-F1, per-class metrics and confusion counts was independently recomputed from its saved predictions and agreed to 1e-12.
- Three main families each received 12 candidates and 60 fits. All fits converged. Full grids, fold timings, dimensions, warnings and preprocessing hashes are in the shared log. Majority/kNN are explicitly baselines.
- All 60 re-run softmax fold accuracy and macro-F1 values exactly match the existing softmax log. Existing preprocessor, softmax files and split/fold manifests remain unchanged.
- Selected forest OOF accuracy is 558/606, 92.0792%. Report projection is 92.1%, explicitly a tuning-CV estimate, not an independent hidden-test measurement. Paired differences and missing-song error slices are labelled descriptive, not causal or significance evidence.

## Code and runtime

- `python -m pytest tests softmax/tests -q`: 15 passed, no skips after artifacts were exported.
- CNB synthetic tests cover both weight-normalization modes, scores, labels, normalized scores, zero vectors, empty input, export/load and invalid negative/non-finite/dimension inputs.
- Real-artifact tests cover every training row, missing text/pay, unseen words/options, full CSV headers in reordered columns, absent ID/label columns, and zero-row CSVs.
- A fresh process blocks sklearn/scipy/matplotlib imports and predicts 60 rows successfully. A separate bundled runtime without those libraries produced 60 predictions in 9.238 seconds including import startup, below the one-minute course limit. This is a local timing, not a guarantee for every machine.
- CNB parameters, preprocessing and manifest together occupy 71,732 bytes. Inference imports only standard libraries, numpy, pandas and the included local inference/preprocessor modules. No networking or pickle loading is required.
- Summarization verifies the input CSV's SHA-256 before using source-row positions. A regression test rejects a reordered file and accepts an identical relocated file after deleting the original.
- Original experiment source hashes are retained in `environment.json`; post-review fixes are recorded separately in `reviewed_source_sha256.json`. No models were retuned after examining error slices.

## Two-axis code review

The code-review skill's Standards and Spec reviews used fresh read-only subagents and included uncommitted changes since starting commit 596e735.

- Standards found a custom-CSV summary join risk. It was fixed with recorded paths, explicit relocation support and hash validation; the focused recheck passed. A repeated five-family dispatch was noted as optional cleanup and retained because the current implementation is small and readable.
- Spec found missing per-class metrics in the report. The Results table now includes all 45 precision/recall/F1 values for the five selected models; the reviewer reconciled every displayed value with the CSV and passed the focused recheck.
- No remaining material review finding. Team freeze and final prediction integration are documented dependencies, not completed work.

## Document checks

- Generated PDF has exactly two US-letter pages. Executive Summary is one paragraph under one-quarter page. The Results section occupies exactly one page.
- Both final page renders and all six figures were inspected. Tables, labels, confusion counts and figure axes fit without clipping or overlap. No overfull/underfull LaTeX warning.
- The PDF explicitly identifies itself as Role 4 report sections. It does not claim to be the complete team report or a final deployed-model decision.
- Raw training CSV and virtual environment are excluded from deliverable archives. No course submission has been performed.
