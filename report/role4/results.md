The reference forest leads by 0.98 macro-F1 percentage points over CNB and 1.49 over softmax. The paired forest-minus-CNB differences have SD 2.96 points, so these folds do not establish a decisive superiority claim. The reference forest is the recommended candidate, pending team freeze and integration into pred.py. Its selected settings are unigram text, 200 trees, unlimited depth and minimum leaf size 1.

| Model | Text | Accuracy, mean +/- SD | Macro-F1, mean +/- SD |
|---|---|---:|---:|
| Random forest reference | uni | 92.09 +/- 2.10% | 0.921 +/- 0.021 |
| Complement NB | uni+bi | 91.11 +/- 2.45% | 0.911 +/- 0.024 |
| Softmax | uni | 90.61 +/- 2.25% | 0.906 +/- 0.022 |
| kNN baseline | uni | 86.14 +/- 0.67% | 0.859 +/- 0.006 |
| Majority baseline | uni | 33.33 +/- 0.00% | 0.167 +/- 0.000 |

SD describes fold variation, not confidence intervals.

| Model | Class | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| Random forest reference | Baseball | 0.893 | 0.946 | 0.918 |
| Random forest reference | Basketball | 0.913 | 0.941 | 0.927 |
| Random forest reference | Soccer | 0.962 | 0.876 | 0.917 |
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

The forest correctly classified 558 of 606 out-of-fold rows. Soccer had the lowest recall, 87.6%, compared with 94.6% for Baseball and 94.1% for Basketball. Of the 25 Soccer errors, 14 were predicted as Baseball and 11 as Basketball. Accuracy was 93.8% on the 499 rows with a song answer and 84.1% on the 107 rows missing one. This post-hoc association is not evidence that missingness causes errors; it can be confounded by class and respondent differences. No features or settings were changed after examining these errors.

Our single-number projected hidden-test accuracy is 92.1%, the pooled grouped out-of-fold accuracy of the selected forest, consistent with its 92.09% mean fold accuracy and 2.10-point fold SD. This is a development estimate, not an untouched test measurement: tuning used the same folds, and hidden responses from TAs/instructors may differ from student responses. Reserved validation and internal test remain unevaluated until the team freezes its final model and deployment implementation.
