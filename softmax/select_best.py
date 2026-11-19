"""Best candidate by mean macro-F1; ties (within 0.005) -> higher accuracy, then fewer features."""
import json

import pandas as pd

s = pd.read_csv("softmax/results/softmax_summary.csv")
near = s[s.macro_f1_mean >= s.macro_f1_mean.max() - 0.005]
best = near.sort_values(["accuracy_mean", "n_features"], ascending=[False, True]).iloc[0]
cfg = {"text_mode": best.text_setting, "C": float(best.value),
       "macro_f1_mean": float(best.macro_f1_mean), "accuracy_mean": float(best.accuracy_mean),
       "n_features": int(best.n_features)}
json.dump(cfg, open("softmax/results/softmax_best_config.json", "w"), indent=1)
print(cfg)

for r in s.sort_values(["text_setting", "value"]).itertuples():
    print(f"{r.text_setting:15s} C={r.value:<7g} F1={r.macro_f1_mean:.4f}±{r.macro_f1_std:.4f} "
          f"acc={r.accuracy_mean:.4f}±{r.accuracy_std:.4f}")
