# Methodology: Preprocessing and Validation Setup (Role 2)

## Shared preprocessing

All three model families receive the same feature matrix from `preprocess.py`. Cleaning matches `de_analysis.py` (Unicode / case / whitespace normalisation, field-specific non-answers, sport-name and redaction stripping, typed-price parsing) so exploration decisions carry into training and into `pred.py` without importing matplotlib.

**Numeric block (5 columns).** `ease` is coerced to float. The three Likert items map to 1–5. `pay` is parsed to a scalar (single amount, range midpoint, or zero-words → 0); foreign currency, qualitative, ambiguous, and blank answers are treated as missing. Usable amounts are capped at the training 99th percentile, then `log1p`. Missing numeric cells (including unusable pay) are filled with the training median of that column, then every numeric column is min-max scaled to `[0, 1]` with training minima and maxima. Scaling keeps L2 / distance methods comparable across blocks and keeps inputs non-negative for Complement NB; trees are unaffected.

**Multi-hot (21 columns on the full training fit).** `where`, `seasons`, and `music` become one binary column per option seen in the fit rows (7 + 4 + 10). Options are stored in sorted order. Unseen options at transform time are ignored (all zeros for that row on known columns).

**Text (TF-IDF, per field).** For `food`, `colour`, `song`, and `feel`, missing answers (blank, `n/a`, field-specific non-answers, lone redaction tokens) become a zero vector plus a missing flag. Present answers are tokenised to words; the search compares unigram-only vs unigram+adjacent-bigram. Vocabulary keeps terms with document frequency ≥ 2, at most 500 per field, ranked by document frequency with alphabetical ties. TF is `1 + log(count)`; IDF is `log((1 + n) / (1 + df)) + 1`. Each field’s TF-IDF block is L2-normalised. Unseen words get weight 0.

**Missing flags (5 columns).** Binary indicators for missing `food`, `colour`, `song`, `feel`, and unusable/blank `pay`. Song missingness differs by sport in exploration, so the flags are predictive signal, not only imputation bookkeeping.

**Layout and constraints.** Fixed column order is: 5 numeric → multi-hot → four TF-IDF blocks → 5 flags. Fit on all 202 training respondents with unigram text yields **706** columns (matches the exported softmax weights). `transform` rejects non-finite values. Parameters (`medians`, ranges, pay cap, option lists, vocabularies, IDFs, `text_mode`) save/load as JSON so fold evaluation and `pred.py` reuse the same numbers. `id` and `label` are never features and are independently optional. Official feature headers are matched by name, so removing either metadata column preserves the feature matrix.

## Validation setup (no respondent leakage)

Respondent IDs were shuffled once with seed 311 into 202 training / 44 validation / 44 internal-test respondents (`splits/`). Exploration and the CV search use **training respondents only**.

Tuning uses five grouped folds over those 202 IDs (`folds.json`, sizes 41/41/40/40/40). In each round the preprocessor is **refit on that round’s training rows only**, then applied unchanged to the held-out fold. A respondent’s three sport rows always stay together, so writing style and answers cannot leak across the fold boundary. Validation and internal-test IDs are not read during the search.

After a family picks its best configuration by mean macro-F1 (ties: higher mean accuracy, then smaller feature count / artifact), that pipeline is refit on all 202 training respondents for export. The reserved validation and internal-test sets remain unused until the team’s planned final checks; they never determine vocabulary, medians, or hyperparameters.

## Prediction script

`pred.py` defines `predict_all(csv_filename)`, loads the saved preprocessor JSON and the current winner’s numpy parameters (`forest/artifacts/`: unigram random forest, unlimited depth, leaf size 1, 200 trees), builds the feature matrix with the same `Preprocessor`, and returns one sport label per row. Softmax and Complement NB exports remain in the repo if the team re-freezes. Runtime imports are limited to the standard library, numpy, and pandas.
