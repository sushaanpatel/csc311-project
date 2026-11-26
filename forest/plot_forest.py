"""Tuning plot: validation macro-F1 (mean ± std over 5 grouped folds) against max_depth,
one line per (min_samples_leaf, text setting); dashed lines show training accuracy.
Run from the repo root:  python -m forest.plot_forest
"""
import os

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

s = pd.read_csv("forest/results/forest_summary.csv", keep_default_na=False)
order = {"4": 0, "8": 1, "None": 2}
s = s.assign(x=s.max_depth.map(order))

fig, ax = plt.subplots(figsize=(5.5, 3.6))
styles = {("unigram", 1): "#0072B2", ("unigram", 5): "#56B4E9",
          ("unigram+bigram", 1): "#D55E00", ("unigram+bigram", 5): "#E69F00"}
for (mode, leaf), g in s.groupby(["text_setting", "min_samples_leaf"]):
    g = g.sort_values("x")
    c = styles[(mode, leaf)]
    offset = (-0.06 if mode == "unigram" else 0.06) + (-0.02 if leaf == 1 else 0.02)
    ax.errorbar(g.x + offset, g.macro_f1_mean, yerr=g.macro_f1_std, marker="o", capsize=3,
                color=c, label=f"{mode}, leaf={leaf}")
    ax.plot(g.x + offset, g.train_accuracy_mean, ls="--", lw=0.8, color=c, alpha=0.7)
ax.set_xticks(range(3), ["4", "8", "unlimited"])
ax.set_xlabel("max_depth")
ax.set_ylabel("Score (5 grouped folds)")
ax.set_title("Random forest: validation macro-F1 (solid) vs training accuracy (dashed)")
ax.title.set_fontsize(9)
ax.legend(fontsize=7, loc="lower right")
os.makedirs("forest/figures", exist_ok=True)
fig.tight_layout()
fig.savefig("forest/figures/forest_depth_curve.png", dpi=200)
print("saved forest/figures/forest_depth_curve.png")
