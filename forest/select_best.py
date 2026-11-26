"""Best forest candidate by mean macro-F1 (proposal 2.4).

Candidates within 0.005 of the best mean macro-F1 count as tied; ties go to higher mean
accuracy, then to the smaller exported artifact (mean total tree nodes is the size proxy).
Run from the repo root:  python -m forest.select_best
"""
import json

import pandas as pd

s = pd.read_csv("forest/results/forest_summary.csv", keep_default_na=False)
near = s[s.macro_f1_mean >= s.macro_f1_mean.max() - 0.005]
best = near.sort_values(["accuracy_mean", "total_nodes_mean"], ascending=[False, True]).iloc[0]
depth = None if best.max_depth == "None" else int(best.max_depth)
cfg = {"text_mode": best.text_setting, "max_depth": depth,
       "min_samples_leaf": int(best.min_samples_leaf),
       "macro_f1_mean": float(best.macro_f1_mean), "macro_f1_std": float(best.macro_f1_std),
       "accuracy_mean": float(best.accuracy_mean), "accuracy_std": float(best.accuracy_std),
       "train_accuracy_mean": float(best.train_accuracy_mean),
       "total_nodes_mean": float(best.total_nodes_mean), "n_features": float(best.n_features),
       "n_tied_within_0.005": int(len(near))}
json.dump(cfg, open("forest/results/forest_best_config.json", "w"), indent=1)
print(cfg)

order = {"4": 0, "8": 1, "None": 2}
s = s.assign(_d=s.max_depth.map(order)).sort_values(["text_setting", "_d", "min_samples_leaf"])
for r in s.itertuples():
    print(f"{r.text_setting:15s} depth={r.max_depth:<4s} leaf={r.min_samples_leaf} "
          f"F1={r.macro_f1_mean:.4f}±{r.macro_f1_std:.4f} acc={r.accuracy_mean:.4f}±{r.accuracy_std:.4f} "
          f"train_acc={r.train_accuracy_mean:.3f} nodes={r.total_nodes_mean:.0f}")
