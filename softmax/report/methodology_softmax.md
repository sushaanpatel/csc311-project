# Methodology: Softmax Regression (draft)

## Why softmax regression suits this data
The final preprocessed input has 706 features (fit on all 202 training respondents) against only 202 respondents. Most of these are sparse, additive bag-of-words cues from four free-text fields (TF-IDF, L2-normalised per field), plus a few min-max scaled numeric/Likert/price features, multi-select indicators and missing-value flags. A linear softmax model adds up evidence from many weak cues and has no interaction terms to overfit. With p > n, L2 regularisation keeps the weights stable and the solution unique. The model is also a single matrix product at inference time, so it exports as a numpy array.

## Training setup
- Loss: multiclass (softmax) cross-entropy with an L2 penalty on the weights (intercept unpenalised); `sklearn.linear_model.LogisticRegression(solver="lbfgs", penalty="l2")`.
- Optimiser: L-BFGS (full batch). There is no learning rate and no schedule, and no early stopping; training runs to the solver tolerance. `max_iter=2000`. All 60 CV fits converged (maximum 66 iterations, no ConvergenceWarning); any non-convergence raises an error rather than being accepted.
- Seed: 311 (`random_state`; L-BFGS is deterministic, so the seed has no effect on results).
- Versions (from `softmax/results/softmax_env.txt`): Python 3.14.7, scikit-learn 1.9.1, numpy 2.5.5, pandas 3.1.1.
- Inference: custom numpy-only code (`softmax/softmax_np.py`: `logits = X @ W.T + b`, argmax or stable softmax). The parity test checks that labels equal sklearn's and probabilities agree within 1e-9, including rows with missing text and unseen words. Exported parameters are in `softmax/artifacts/softmax_params.npz` (3 x 706 weights, 17.4 KB) with the fitted preprocessor in `softmax_params_preprocessor.json`.

## Hyperparameters
- Searched: inverse regularisation strength C in {0.001, 0.01, 0.1, 1, 10, 100} (log-spaced, one value per decade) crossed with text setting in {unigram, unigram+bigram}. This is an exhaustive grid of 12 candidates x 5 folds = 60 fits.
- Selection metric: mean macro-F1 over the 5 held-out folds. A candidate within 0.005 of the best is preferred if it has higher mean accuracy, then fewer features (feature count is used as a proxy for artifact size).
- Evidence (`softmax/figures/softmax_C_curve.png`): both text settings rise from C=0.001, peak at C=0.1, stay close at C=1, then decline toward C=100. The peak is interior, so the grid was not extended. Best candidate: unigram, C=0.1, macro-F1 0.9060 ± 0.0224, accuracy 0.9061 ± 0.0225 (mean ± std across folds). The closest competitor, unigram+bigram at C=0.1, scored 0.9027 ± 0.0230, which is inside the fold-to-fold std. Bigrams doubled the CV feature count (632 vs 1262 in the logged folds) without improving the score.
- The selected configuration is refit on all 202 training respondents for export.
- Pooled held-out confusion (best config; `softmax/results/softmax_confusion.csv`): Soccer is the hardest class (recall 0.856), mostly mislabelled as Baseball (17) and Basketball (12).

## Validation setup
5 folds grouped by respondent (`folds.json`, 41/41/40/40/40 respondents), so rows from the same respondent never appear in both the training and held-out part. The preprocessor (imputation medians, scaling bounds, vocabulary, IDF) is refit on the training part of each fold and applied to the held-out part. Only the 202 training respondents were used; validation and internal-test respondents were not read.

> **NOTE (do not remove before submission):** all three model families must be tuned with the same protocol before they are compared. The softmax numbers above are CV scores on training respondents only and must not be compared with another family's score until it has had an equal tuning budget. TODO: add the cross-family comparison once the other families are tuned.

Shared preprocessing and the grouped validation protocol are documented in `report/methodology_preprocessing.md`.
