Brandon's forest leads by 0.98 macro-F1 percentage points over CNB and 1.49 over softmax. The paired forest-minus-CNB differences have SD 2.96 points, so these folds do not establish a decisive superiority claim. The selected forest for pred.py uses unigram text, 200 trees, unlimited depth and minimum leaf size 1.

| Model | Text | Accuracy, mean +/- SD | Macro-F1, mean +/- SD |
|---|---|---:|---:|
| Random forest | uni | 92.09 +/- 2.10% | 0.921 +/- 0.021 |
| Complement NB | uni+bi | 91.11 +/- 2.45% | 0.911 +/- 0.024 |
| Softmax | uni | 90.61 +/- 2.25% | 0.906 +/- 0.022 |
| kNN baseline | uni | 86.14 +/- 0.67% | 0.859 +/- 0.006 |
| Majority baseline | uni | 33.33 +/- 0.00% | 0.167 +/- 0.000 |

SD describes fold variation, not confidence intervals.

| Model | Class | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| Random forest | Baseball | 0.893 | 0.946 | 0.918 |
| Random forest | Basketball | 0.913 | 0.941 | 0.927 |
| Random forest | Soccer | 0.962 | 0.876 | 0.917 |
| Complement NB | Baseball | 0.877 | 0.921 | 0.899 |
| Complement NB | Basketball | 0.889 | 0.955 | 0.921 |
| Complement NB | Soccer | 0.977 | 0.856 | 0.913 |
| Softmax | Baseball | 0.886 | 0.921 | 0.903 |
| Softmax | Basketball | 0.905 | 0.941 | 0.922 |
| Softmax | Soccer | 0.930 | 0.856 | 0.892 |
| kNN baseline | Baseball | 0.826 | 0.916 | 0.869 |
| kNN baseline | Basketball | 0.850 | 0.926 | 0.886 |
| kNN baseline | Soccer | 0.926 | 0.743 | 0.824 |
| Majority baseline | Baseball | 0.333 | 1.000 | 0.500 |
| Majority baseline | Basketball | 0.000 | 0.000 | 0.000 |
| Majority baseline | Soccer | 0.000 | 0.000 | 0.000 |

The forest correctly classified 558 of 606 out-of-fold rows. Soccer had the lowest recall, 87.6%, compared with 94.6% for Baseball and 94.1% for Basketball. Of the 25 Soccer errors, 14 were predicted as Baseball and 11 as Basketball. Accuracy was 93.8% on the 499 rows with a song answer and 84.1% on the 107 rows missing one. This post-hoc association is not causal evidence. No settings changed after this analysis.

Forest tuning curves by maximum depth, minimum leaf size and text setting. Solid curves show validation macro-F1; dashed curves show training accuracy. Error bars show one standard deviation across five grouped folds. The curves are from the original forest search; tables use the shared evaluation run.

Our single-number projected hidden-test accuracy is 92.1%, the pooled grouped out-of-fold accuracy of Brandon's forest. Mean fold accuracy is 92.09% with SD 2.10 points. Tuning used these folds, so the estimate may be optimistic; staff-authored hidden responses may differ. Reserved validation and internal test remain unevaluated.
