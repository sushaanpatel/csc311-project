"""What the food and feel answers actually say, overall and by sport (training rows only).

    python -m exploration.food_feel            # from the repo root

Fixes the proposal review finding that food and feel were described only by missing and
unique counts. Uses the proposal's own split (de_analysis.split_by_respondent, seed 311,
202 training respondents = 606 rows) and its cleaning rules (normalise_text,
is_missing_answer). Validation and internal-test rows are dropped before anything is counted.

Counting method. An answer "mentions" a theme if its normalised text matches the theme's
pattern below at least once; repeating a word in one answer still counts once. Each share
is (answers mentioning the theme) / (non-missing answers), overall or within one sport.
Themes group spelling variants the preprocessor keeps as separate words (hot dog / hotdog /
hotdogs, excited / exciting / excitement), so they describe the content, not the features.

Writes splits/food_feel_themes.csv, splits/food_feel_top_answers.csv, splits/food_feel.json.
"""
import json
import os
import re

import pandas as pd

import de_analysis as de

DATA = "csc311_project_training_202609.csv"
OUT_DIR = "splits"
N_TOP_ANSWERS = 8

THEMES = {
    "food": {
        "beer": r"\bbeers?\b",
        "hot dog": r"\bhot ?dogs?\b",
        "soda, pop or cola": r"\b(?:sodas?|pop|cokes?|cola|coca|pepsi|soft drinks?)\b",
        "popcorn": r"\bpopcorn\b",
        "pizza": r"\bpizzas?\b",
        "chicken or wings": r"\b(?:chicken|wings?)\b",
        "fries": r"\bfries\b",
        "chips": r"\bchips\b",
        "nachos": r"\bnachos?\b",
        "burger": r"\b(?:ham)?burgers?\b",
        "peanuts": r"\bpeanuts?\b",
        "sports drink": r"\b(?:gatorade|powerade|sports? drinks?)\b",
        "water": r"\bwater\b",
    },
    "feel": {
        "excited, exciting, excitement": r"\bexcit\w*|\bexited\b",
        "bored, boring": r"\bbor(?:ed|ing|edom)\b",
        "happy, fun, joy": r"\b(?:happy|happiness|fun|joy\w*)\b",
        "nervous, tense, anxious": r"\b(?:nervous\w*|tense|tension|anxious|anxiety|stress\w*)\b",
        "energetic, hyped, thrilled": r"\b(?:energ\w*|hype\w*|pumped|adrenaline|thrill\w*)\b",
        "interested, engaged, entertained": r"\b(?:interest\w*|engag\w*|entertain\w*|intrigu\w*)\b",
        "relaxed, calm": r"\b(?:relax\w*|calm\w*|chill\w*|peaceful)\b",
        "neutral, indifferent, nothing": r"\b(?:neutral|indifferent|nothing|meh)\b",
        "confused": r"\bconfus\w*",
        "anticipation, suspense": r"\b(?:anticipat\w*|suspense\w*)\b",
    },
}


def training_rows(csv_path=DATA):
    train, _, _ = de.split_by_respondent(de.load_survey(csv_path))
    return train


def field_summary(train, field):
    """Theme shares and the most common exact answers for one free-text field."""
    text = train[field].map(de.normalise_text)
    present = ~text.map(lambda t: de.is_missing_answer(field, t))
    answers, labels = text[present], train.label[present]
    n_by_class = labels.value_counts().reindex(de.CLASSES).astype(int)

    theme_rows, any_theme = [], pd.Series(False, index=answers.index)
    for theme, pattern in THEMES[field].items():
        hit = answers.str.contains(pattern, regex=True)
        any_theme |= hit
        row = {"field": field, "theme": theme, "n_answers": int(hit.sum()),
               "all": hit.mean()}
        for k in de.CLASSES:
            row[k] = hit[labels == k].mean()
        row["gap"] = max(row[k] for k in de.CLASSES) - min(row[k] for k in de.CLASSES)
        theme_rows.append(row)

    top = answers.value_counts().head(N_TOP_ANSWERS)
    top_rows = []
    for answer, count in top.items():
        row = {"field": field, "answer": answer, "count": int(count), "all": count / len(answers)}
        for k in de.CLASSES:
            row[k] = int(((answers == answer) & (labels == k)).sum())
        top_rows.append(row)

    words = answers.map(lambda t: len(de.extract_words(t)))
    stats = {
        "n_rows": int(len(train)), "n_present": int(present.sum()),
        "n_missing": int((~present).sum()), "n_present_by_class": n_by_class.to_dict(),
        "n_unique_answers": int(answers.nunique()),
        "share_unique_once": float((answers.value_counts() == 1).sum() / len(answers)),
        "median_words": float(words.median()), "mean_words": float(words.mean()),
        "share_matching_any_theme": float(any_theme.mean()),
        "share_top_answers": float(top.sum() / len(answers)),
    }
    return theme_rows, top_rows, stats


def main(csv_path=DATA, out_dir=OUT_DIR):
    train = training_rows(csv_path)
    assert len(train) == 606 and train.id.nunique() == 202, "expected the 202-respondent split"
    themes, tops, stats = [], [], {}
    for field in ("food", "feel"):
        t, a, s = field_summary(train, field)
        themes += t
        tops += a
        stats[field] = s
    themes = pd.DataFrame(themes).sort_values(["field", "all"], ascending=[False, False])
    tops = pd.DataFrame(tops)
    themes.to_csv(os.path.join(out_dir, "food_feel_themes.csv"), index=False, float_format="%.4f")
    tops.to_csv(os.path.join(out_dir, "food_feel_top_answers.csv"), index=False, float_format="%.4f")
    with open(os.path.join(out_dir, "food_feel.json"), "w") as fh:
        json.dump({"method": __doc__.split("Counting method.")[1].split("Writes")[0].strip(),
                   "patterns": THEMES, "stats": stats}, fh, indent=1)

    pct = lambda x: f"{100 * x:4.0f}"
    for field in ("food", "feel"):
        s = stats[field]
        print(f"\n{field}: {s['n_present']} of {s['n_rows']} answers present, "
              f"{s['n_unique_answers']} distinct, median {s['median_words']:.0f} words, "
              f"{100 * s['share_matching_any_theme']:.0f}% match a theme")
        print(f"  {'theme':34s}  all  Base Bask Socc  gap")
        for _, r in themes[themes.field == field].iterrows():
            print(f"  {r.theme:34s} {pct(r['all'])} {pct(r.Baseball)} {pct(r.Basketball)} "
                  f"{pct(r.Soccer)} {pct(r.gap)}")
        print("  top answers:", ", ".join(f"{r.answer!r} {r['count']}"
                                         for _, r in tops[tops.field == field].iterrows()))


if __name__ == "__main__":
    main()
