# CSC311 project

Team repo for the Fall 2026 CSC311 sport-classification project.

## Layout

| Path | Role |
|------|------|
| `preprocess.py` | Shared preprocessor (Role 2): `fit` / `transform` / `save` / `load` |
| `pred.py` | MarkUs entrypoint: `predict_all(csv_filename)` |
| `forest/` | Random-forest tuning, export, numpy inference (current `pred.py` winner) |
| `softmax/` | Softmax tuning, export, numpy inference |
| `de_analysis.py` | Proposal exploration script |
| `folds.json`, `make_folds.py`, `splits/` | Grouped CV folds and train/val/test ID manifests |
| `report/methodology_preprocessing.md` | Shared preprocessing + validation write-up (Role 2) |
| `tests/` | Preprocessor and `pred.py` checks |
| `tools/check_pred.py` | Pre-submission checks for `pred.py` |

Place `csc311_project_training_202609.csv` at the repo root for training / full parity tests (not committed).

## Prediction script

```bash
python pred.py path/to/rows.csv
```

From Python:

```python
from pred import predict_all
labels = predict_all("path/to/rows.csv")
```

`pred.py` may import only the standard library, numpy, and pandas. It loads:

- `forest/artifacts/forest_params_preprocessor.json`
- `forest/artifacts/forest_params.npz` (winner: unigram forest, unlimited depth, leaf 1, 200 trees)
- `forest/forest_np.py` for numpy-only inference

## Tests

```bash
python tests/test_preprocess.py
python tests/test_pred.py
# or
python -m pytest tests/ -q

# optional course checker (needs training CSV for parity):
python tools/check_pred.py .
```

## Role four evaluation and report inserts

Muhammad's CNB, baselines, common experiment log and report inserts are documented in [the Role 4 handoff](report/role4/HANDOFF.md). Its pending prediction-integration note predates Khizar's integrated `pred.py`. Reserved validation and internal-test sets remain unused.

Current roles: Brandon 1, Khizar 2, Sushaan 3, Muhammad 4.

## Assembled final report

The complete group 65395 report is [report/final/report.pdf](report/final/report.pdf), with [editable LaTeX](report/final/report.tex), [assembly notes](report/final/ASSEMBLY.md) and [verification](report/final/VERIFICATION.md). It integrates all four roles and uses the reviewed forest-backed prediction entrypoint. All section limits pass. The report underwent GPT-6.2 Astra review with extra-high reasoning; its findings were addressed.

Sushaan can replace his short contribution takeaway sentence with his own wording before submission. His current sentence is an evidence-based draft. Khizar's supplied contribution and takeaway have been incorporated. The report's 92.1% projected accuracy comes from selected-candidate grouped CV, not an independent test evaluation. Reserved holdouts remain unevaluated.

For the prediction checker, pass a directory containing only the six runtime files listed in the assembly notes. Checking the entire development repository will correctly flag training-only dependencies that do not belong in the prediction submission.
