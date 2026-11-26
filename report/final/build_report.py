"""Generate final-report tables and tuning figure from committed experiment outputs.

Run from the repository root: python -m report.final.build_report
Then: cd report/final && tectonic -X compile report.tex --keep-intermediates
This script does not load survey responses or fit models.
"""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RESULTS = ROOT / "evaluation/results"
CLASSES = ["Baseball", "Basketball", "Soccer"]
NAMES = {"random_forest": "Random forest", "complement_nb": "Complement NB",
         "softmax": "Softmax", "knn": "kNN baseline", "majority": "Majority baseline"}
ORDER = list(NAMES)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    table = pd.read_csv(RESULTS / "family_comparison.csv").set_index("model")
    configs = json.loads((RESULTS / "selected_configs.json").read_text())
    rec = json.loads((RESULTS / "recommendation.json").read_text())
    require(rec["model"] == "random_forest", "Review final-model prose if recommendation changes")
    expected = {
        "random_forest": ("unigram", {"max_depth": None, "min_samples_leaf": 1, "n_estimators": 200}),
        "softmax": ("unigram", {"C": .1}),
        "complement_nb": ("unigram+bigram", {"alpha": .1, "norm": False}),
        "knn": ("unigram", {"n_neighbors": 11})}
    for model, (mode, params) in expected.items():
        require(configs[model]["text_setting"] == mode and configs[model]["params"] == params,
                f"Review {model} prose if selected configuration changes")
    require(table.n_folds.eq(5).all(), "Five complete folds required")
    rows = [r"\begin{tabular}{@{}llcc@{}}\toprule",
            r"Model & Text & Accuracy & Macro-F1 \\\midrule"]
    for model in ORDER:
        r = table.loc[model]
        mode = "Uni+bi" if "+" in r.text_setting else "Uni"
        rows.append(f"{NAMES[model]} & {mode} & "
                    f"${100*r.accuracy_mean:.2f}\\pm{100*r.accuracy_std:.2f}\\%$ & "
                    f"${r.macro_f1_mean:.3f}\\pm{r.macro_f1_std:.3f}$ " + r"\\")
    rows.append(r"\bottomrule\end{tabular}")
    (OUT / "comparison_table.tex").write_text("\n".join(rows) + "\n")

    per = pd.read_csv(RESULTS / "per_class_metrics.csv").set_index(["model", "class"])
    rows = [r"\begin{tabular}{@{}lccc@{}}\toprule",
            r"Model & Baseball & Basketball & Soccer \\\midrule"]
    for model in ORDER:
        cells = []
        for sport in CLASSES:
            r = per.loc[(model, sport)]
            require(r.support == 202, "Class support changed")
            cells.append(" / ".join(f"{r[metric]:.2f}" for metric in ["precision", "recall", "f1"]))
        rows.append(NAMES[model] + " & " + " & ".join(cells) + r" \\")
    rows.append(r"\bottomrule\end{tabular}")
    (OUT / "class_table.tex").write_text("\n".join(rows) + "\n")

    cm = pd.read_csv(RESULTS / "random_forest_confusion.csv", index_col=0).loc[CLASSES, CLASSES]
    require(np.array_equal(cm.to_numpy(), [[191, 7, 4], [9, 190, 3], [14, 11, 177]]),
            "Review confusion and error-analysis prose if counts change")
    require(abs(np.trace(cm) / cm.to_numpy().sum() - rec["projected_accuracy"]) < 1e-12,
            "Projection must equal pooled OOF accuracy")
    rows = [r"\begin{tabular}{@{}lrrr@{}}\toprule", r"True / predicted & B & Bk & S \\\midrule"]
    for sport in CLASSES:
        rows.append(sport + " & " + " & ".join(str(x) for x in cm.loc[sport]) + r" \\")
    rows.append(r"\bottomrule\end{tabular}")
    (OUT / "confusion_table.tex").write_text("\n".join(rows) + "\n")

    log = pd.read_csv(RESULTS / "experiment_log.csv")
    require(len(log) == 265 and log.converged.all(), "Expected 265 complete fits")
    require(log[log.model == "softmax"].n_iter.max() == 66, "Review solver iteration claim")
    for model in ["random_forest", "softmax", "complement_nb"]:
        group = log[log.model == model]
        require(len(group) == 60 and group.config_id.nunique() == 12, "Grid completeness changed")
        for _, candidate in group.groupby("config_id"):
            require(set(candidate.fold) == set(range(5)), "Missing candidate fold")
    source = pd.read_csv(RESULTS / "candidate_summary.csv")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 2.45), layout="constrained")
    for ax, model, parameter, title in zip(axes, ["softmax", "complement_nb"],
                                           ["C", "alpha"], ["Softmax regression", "Complement NB"]):
        for mode, colour, marker in [("unigram", "#17618b", "o"),
                                     ("unigram+bigram", "#b25322", "s")]:
            s = source[(source.model == model) & (source.text_setting == mode)].copy()
            s["parameter"] = s.params.map(lambda x: json.loads(x)[parameter])
            s = s.sort_values("parameter")
            ax.errorbar(s.parameter, s.macro_f1_mean, yerr=s.macro_f1_std,
                        color=colour, marker=marker, markersize=3.5, capsize=2,
                        linewidth=1.2, label="Unigram" if mode == "unigram" else "Unigram + bigram")
        ax.set_xscale("log")
        ax.set_xlabel("Inverse regularization C" if parameter == "C" else r"Smoothing $\alpha$")
        ax.set_ylabel("Validation macro-F1")
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="y", alpha=.18)
        ax.legend(fontsize=10.5, frameon=False, loc="lower center")
    fig.savefig(OUT / "tuning_linear.pdf")
    plt.close(fig)
    sources = [RESULTS / f for f in ["family_comparison.csv", "per_class_metrics.csv",
               "random_forest_confusion.csv", "candidate_summary.csv", "experiment_log.csv",
               "recommendation.json", "forest_reconciliation.json"]]
    manifest = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    (OUT / "evidence_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Final-report tables, tuning figure and evidence manifest generated")


if __name__ == "__main__":
    main()
