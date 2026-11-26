"""Generate the Data Exploration tables from measured outputs, not hand-entered numbers.

    python -m exploration.food_feel          # refresh splits/food_feel_*.csv first if needed
    python -m report.role1.build_tables
    cd report/role1 && tectonic -X compile role1_sections.tex

Reads splits/results.json (de_analysis.py, training rows only) and splits/food_feel_themes.csv.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
CLASSES = ["Baseball", "Basketball", "Soccer"]
N_THEMES = 7

FEATURES = [  # (results key, display name, type, representation in preprocess.py)
    ("ease", "ease", "numeric 0--10", "median impute, min-max"),
    ("strategy, injury, individual", "strategy, injury, individual", "Likert (3 items)",
     "ordinal 1--5, min-max"),
    ("where", "where", "multi-select", "7 binary columns"),
    ("seasons", "seasons", "multi-select", "4 binary columns"),
    ("music", "music", "multi-select", "10 binary columns"),
    ("food", "food", "free text", "TF-IDF ({food} words) + flag"),
    ("colour", "colour", "free text", "TF-IDF ({colour} words) + flag"),
    ("song", "song", "free text", "TF-IDF ({song} words) + flag"),
    ("feel", "feel", "free text", "TF-IDF ({feel} words) + flag"),
    ("pay", "pay", "number in text", "parse, cap, log1p, flag"),
]


def pct(x, digits=1):
    return f"{100 * x:.{digits}f}"


def vocab_sizes():
    """Words kept per text field by the shared preprocessor fit on all 606 training rows."""
    from forest.tune_forest import load_df
    from preprocess import Preprocessor
    ids = [i for v in json.loads((ROOT / "folds.json").read_text()).values() for i in v]
    pp = Preprocessor("unigram").fit(load_df(ids))
    return {f: len(v) for f, v in pp.p["vocab"].items()}


def features_table(res, vocab):
    rows = {r["feature"]: r for r in res["tables"]["features"]}
    miss = res["missing"]
    lines = []
    for key, name, kind, rep in FEATURES:
        r = rows[key]
        if key in miss and miss[key]["count"] > 0:
            m = miss[key]
            by = "/".join(pct(m["rate"][k], 1) for k in CLASSES)
            p = m["p"]
            p_txt = "$<$0.001" if p < 0.001 else f"{p:.3f}"
        else:
            by, p_txt = "--", "--"
        lines.append(f"{name} & {kind} & {r['missing_pct']:.1f} & {by} & {p_txt} & "
                     f"{r['unique']} & {rep.format(**vocab)} \\\\")
    return "\n".join(lines) + "\n\\bottomrule\n"  # rule inside the file: \input can't precede \noalign


def themes_table(themes):
    def block(field):
        t = themes[themes.field == field].sort_values("all", ascending=False).head(N_THEMES)
        return [f"{r.theme} & {pct(r['all'], 0)} & " +
                " & ".join(pct(r[k], 0) for k in CLASSES) for _, r in t.iterrows()]
    food, feel = block("food"), block("feel")
    return "\n".join(f"{a} & {b} \\\\" for a, b in zip(food, feel)) + "\n\\bottomrule\n"


def main():
    res = json.loads((ROOT / "splits/results.json").read_text(encoding="utf-8"))
    themes = pd.read_csv(ROOT / "splits/food_feel_themes.csv")
    ff = json.loads((ROOT / "splits/food_feel.json").read_text(encoding="utf-8"))["stats"]
    assert res["split"]["train_rows"] == 606, "tables assume the 606-row training split"
    assert ff["food"]["n_present"] == 584 and ff["feel"]["n_present"] == 606, \
        "food/feel counts changed; update the caption denominators in data_exploration.tex"
    (OUT / "table_features.tex").write_text(features_table(res, vocab_sizes()), encoding="utf-8")
    (OUT / "table_food_feel.tex").write_text(themes_table(themes), encoding="utf-8")
    print("wrote table_features.tex and table_food_feel.tex")


if __name__ == "__main__":
    main()
