"""Mean +/- std macro-F1 across the 5 folds against C, one line per text setting."""
import os

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

s = pd.read_csv("softmax/results/softmax_summary.csv")
fig, ax = plt.subplots(figsize=(5, 3.5))
for mode, g in s.groupby("text_setting"):
    g = g.sort_values("value")
    ax.errorbar(g.value, g.macro_f1_mean, yerr=g.macro_f1_std, marker="o", capsize=3, label=mode)
ax.set_xscale("log")
ax.set_xlabel("C (inverse L2 strength)")
ax.set_ylabel("Macro-F1 (mean ± std, 5 grouped folds)")
ax.set_title("Softmax regression: macro-F1 vs C")
ax.legend()
os.makedirs("softmax/figures", exist_ok=True)
fig.tight_layout()
fig.savefig("softmax/figures/softmax_C_curve.png", dpi=200)
