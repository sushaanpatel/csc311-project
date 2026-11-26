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
