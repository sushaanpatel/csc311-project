# Final report checks

Checked November 25, 2026, for group 65395.

## Published requirements

The report follows the supplied Fall 2026 instructions and report template. It includes a one-paragraph executive summary, all 12 input feature types and their representations, training-only exploration, missingness and outlier handling, three tuned model families, optimizer and training settings, grouped validation, complete search grids, metrics beyond accuracy, comparisons, error analysis, a single-number projected accuracy, four contribution bullets and cited references. Figures and tables have captions and explanations.

The final PDF has eight pages including the cover. Body pages 1 and 2 contain Data Exploration, pages 3 through 5 contain Methodology, and page 6 contains Results. Each contribution bullet has at most three sentences. The executive-summary paragraph occupies less than a quarter page. No template instructions, unresolved citations or placeholders remain in the PDF.

## Code and evidence

- All 36 tests passed across `tests`, `softmax/tests` and `forest/tests` after branch integration.
- Each of the ten refitted fold preprocessors matches its saved comparison parameters exactly. The full-training unigram preprocessor matches the stored forest preprocessor exactly.
- The unchanged stored forest matches all 606 training-row reference labels.
- The six-file prediction package passed all six checker checks in the bundled NumPy/pandas-only runtime. It totals 560149 bytes. Sixty-row prediction took about 0.01 seconds inside `predict_all` on this device. Timings are local measurements, not guarantees for every machine.
- No model or artifact was overwritten or regenerated. Only preprocessing parameters were recomputed in memory for equivalence checks.
- Reserved validation and internal-test performance was not inspected or measured. Report evidence remains grouped CV on training respondents, with the tuning and distribution-shift caveats stated.
- Generated comparison and class-metric tables are read from saved experiment outputs. The builder checks complete grids, supports, selected settings, convergence and confusion counts before generation. Source hashes are in `evidence_manifest.json`.
- The final LaTeX build has no overfull boxes, missing citations or unresolved references. All PDF pages were rendered and visually checked.

## Independent review

GPT-6.2 Astra reviewed the report with extra-high reasoning, as requested. It independently reconstructed the reported mean and pooled metrics, confusions and respondent-fold assignments from saved OOF predictions. It found no material issue in the family comparison, chosen forest, 558/606 pooled correct predictions or 92.1% projection.

Its findings and resulting edits were:

1. Corrected the 69% food statistic to use the 584 non-missing responses as denominator, not 446 distinct answers. Also made the non-missing denominator explicit for the Soccer song cue.
2. Enlarged the two exploration figures, the softmax/CNB tuning figure and the original forest plot for readable print labels. Preserved all section limits after rearranging export details and removing repeated prose.
3. Replaced a rounded zero for a rare theme with less than one percent, and labelled rounded option percentages.
4. Removed an unsupported implication that pooled rating histograms showed class overlap, and softened a claim about the joint separability of ratings.
5. Added an explicit rationale for per-sport precision and recall and a brief account of the shared Soccer weakness across the three model families.
6. Rechecked the final rendering and pagination after these changes. Astra performed a final follow-up visual review and found no remaining material error or layout regression.

The original forest plot stays labelled as original-run evidence. Its selected 0.923 macro-F1 and the common rerun's 0.921 are not presented as the same run. All numerical Results tables and the projection use the common rerun.

## Contribution statements

All four contribution and learning statements are included. Brandon, Khizar and Sushaan supplied their drafts, which were edited for clarity; Muhammad authorized his reflection. Sushaan's draft was corrected to avoid implying that cross-validation is mandatory for tuning or that tuning on CV folds eliminates selection optimism. The final PDF was rebuilt and its contribution page checked after these edits. See `ASSEMBLY.md` for rebuild and submission details.

## Brandon's consistency update

Fetched and integrated Brandon's `random-forest` branch through `d61d043` after his message about the rerun. His change adds the shared-harness 0.921 figure next to the original 0.923 in his methodology; it does not replace the original measurements. Model code, stored artifacts, fold scores, summaries and the original tuning image are byte-identical to the previously reviewed files. The final report already explains both runs and uses only the shared rerun for comparison tables, confusion counts and its projection, so no numerical change to the final PDF is required.

Rechecked all final-report evidence hashes, the 59-of-60 fold agreement, the one-correct-prediction difference, the selected forest's mean scores and SDs, and its 558/606 pooled correct predictions directly from saved outputs. All 36 integrated tests passed again. The selected model and 92.1% projection are unchanged. No training or reserved-split evaluation was performed for this check.
