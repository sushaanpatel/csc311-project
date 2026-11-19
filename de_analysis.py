#!/usr/bin/env python3
"""CSC311 project proposal: Data Exploration (training split ONLY).

Usage
    python de_analysis.py path/to/csc311_project_training_202609.csv [out_dir]

Requires Python 3.10+, numpy, pandas and matplotlib.

What the script does
    1. Splits respondents (not rows) into train / validation / internal test with a fixed
       seed and saves the ID manifests. Only the training rows are used after that point.
    2. Audits the features: types, distributions, class balance, missing values, price
       parsing, outliers, duplicates and correlations.
    3. Looks at which features separate the sports: per-class means and SDs, multi-select
       prevalence, word cues and whether a missing answer depends on the sport.
    4. Writes everything to out_dir: results.json, three small CSV tables, the split
       manifests and two figures (PDF and PNG).

The script is organised top to bottom as: configuration, text and price cleaning,
small statistical helpers, one `summarise_*` function per analysis step, table builders,
plotting functions and `main()`.
"""
import argparse
import json
import os
import re
import unicodedata
from collections import Counter

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)

# =============================================================================
# 1. Configuration
# =============================================================================
SEED = 311
N_VAL_RESPONDENTS = 44
N_TEST_RESPONDENTS = 44
N_PERMUTATIONS = 5000              # permutation-test resamples
PRICE_CAP_PERCENTILE = 99          # prices above this training percentile are capped
MIN_DOC_FREQ = 2                   # TF-IDF: keep words that appear in >= 2 answers
MAX_VOCAB_PER_FIELD = 500          # TF-IDF: at most 500 words per text field
MIN_CUE_DOC_FREQ = 10              # word must appear in >= 10 answers to be called a cue
NEAR_CONSTANT_HIGH = 0.85          # option chosen in more than 85% of rows ...
NEAR_CONSTANT_LOW = 0.05           # ... or fewer than 5% of rows is "near constant"

COLUMN_NAMES = ["id", "ease", "strategy", "injury", "individual", "where", "seasons",
                "music", "food", "colour", "song", "feel", "pay", "label"]
CLASSES = ["Baseball", "Basketball", "Soccer"]
CLASS_COLOURS = {"Baseball": "#0072B2", "Basketball": "#E69F00", "Soccer": "#009E73"}
BAR_COLOUR = "#4C6A92"

LIKERT_CODES = {"strongly disagree": 1, "disagree": 2, "neutral": 3, "agree": 4,
                "strongly agree": 5}
LIKERT_FIELDS = ["strategy", "injury", "individual"]
MULTI_SELECT_FIELDS = ["where", "seasons", "music"]
TEXT_FIELDS = ["food", "colour", "song", "feel"]
NUMERIC_COLUMNS = ["ease", "strategy_n", "injury_n", "individual_n"]  # *_n = coded Likert
NUMERIC_LABELS = {"ease": "Ease (0–10)", "strategy_n": "Strategy (1–5)",
                  "injury_n": "Injury risk (1–5)", "individual_n": "Individual vs team (1–5)"}

# Short labels for the heat-map in Figure 2.
SHORT_OPTION_LABELS = {
    "Outdoor public space": "Outdoor public", "School or university facility": "School/university",
    "Community recreation facility": "Community rec.", "Private sports facility": "Private facility",
    "Indoor facility": "Indoor facility", "At home or nearby": "Home/nearby",
    "Others": "Other place", "Hip-hop or rap": "Hip-hop/rap",
    "Electronic or dance": "Electronic/dance", "No particular type": "No particular",
    "Folk or traditional": "Folk/trad.", "Classical or jazz": "Classical/jazz",
    "Other": "Other music"}

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})


# =============================================================================
# 2. Cleaning helpers: free text and prices
# =============================================================================
def normalise_text(value):
    """Unicode-normalise, drop non-breaking spaces, collapse whitespace, lower-case.
    Missing cells (NaN/None) become the empty string."""
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKC", str(value)).replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip().lower()


# Answers that count as "missing" once normalised. Blank, n/a and "-" are missing in every
# text field. For song, colour and food we also treat explicit non-answers as missing. For
# `feel`, "nothing" or "bored" are real answers and are kept, and "no particular food" is
# kept as an answer too.
_BLANK_MARKERS = r"n/?a|na|-+|null|nan"
_NON_ANSWERS = (r"none|nothing|nil|no|nope|no idea|unsure|not sure|idk|i don'?t know"
                r"(?: any)?(?: songs?)?|don'?t know|don'?t have|no choice")
MISSING_PATTERNS = {
    "song": re.compile(rf"^(?:{_BLANK_MARKERS}|{_NON_ANSWERS}|no particular songs?|\[[^\]]*\])\.?$"),
    "colour": re.compile(rf"^(?:{_BLANK_MARKERS}|{_NON_ANSWERS}|no particular colou?rs?)\.?$"),
    "food": re.compile(rf"^(?:{_BLANK_MARKERS}|{_NON_ANSWERS})\.?$"),
    "feel": re.compile(rf"^(?:{_BLANK_MARKERS})\.?$"),
}


def is_missing_answer(field, text):
    """True if a normalised answer is empty or a non-answer for this field."""
    return text == "" or bool(MISSING_PATTERNS[field].match(text))


SPORT_NAMES = re.compile(r"\b(?:soccer|baseball|basketball)\b")


def extract_words(text):
    """Words used for TF-IDF: drop URLs, [redaction placeholders] and the sport names."""
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\[[^\]]*\]", " ", text)
    text = SPORT_NAMES.sub(" ", text)
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text)


FOREIGN_CURRENCY = re.compile(
    r"€|£|¥|₹|₩|\b(?:eur|euros?|gbp|pounds?|yen|jpy|rmb|cny|yuan|rupees?|inr|won|krw|"
    r"pesos?|mxn|aud|chf|francs?)\b")
ZERO_WORDS = re.compile(r"\b(?:zero|free|none|nothing|nil)\b")
NUMBER = r"(\d+(?:\.\d+)?)\s*(k\b)?"          # 150, 2.5, 3k


def parse_price(raw_answer):
    """Turn a typed price into (value, status).

    status is one of: blank, single, range, zero, ambiguous, foreign, qualitative.
    A range such as "$150-200" becomes its midpoint. Several unrelated numbers, a foreign
    currency or a purely verbal answer give value NaN (unusable). Currencies are not
    converted.
    """
    text = normalise_text(raw_answer)
    if text in ("", "n/a", "na", "-"):
        return np.nan, "blank"
    if FOREIGN_CURRENCY.search(text):
        return np.nan, "foreign"
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)                  # 1,000 -> 1000
    amounts = [float(a) * (1000 if k else 1) for a, k in re.findall(NUMBER, text)]
    if not amounts:
        return (0.0, "zero") if ZERO_WORDS.search(text) else (np.nan, "qualitative")
    if len(amounts) == 1:
        return amounts[0], "single"
    looks_like_range = re.search(r"\d\s*(?:k\s*)?(?:-|–|—|to)\s*[$a-z ]*\d", text)
    if len(amounts) == 2 and looks_like_range:
        return sum(amounts) / 2, "range"
    return np.nan, "ambiguous"


# =============================================================================
# 3. Small statistical helpers
# =============================================================================
def split_options(cell):
    """'Pop,Rock' -> {'Pop', 'Rock'} for a multi-select answer."""
    if pd.isna(cell):
        return set()
    return {part.strip() for part in str(cell).split(",") if part.strip()}


def permutation_pvalue(flag_matrix, rng, n_permutations=N_PERMUTATIONS):
    """Does a 0/1 flag (e.g. 'answer missing') occur at different rates for the 3 sports?

    flag_matrix has one row per respondent and one column per sport. A respondent's three
    rows are not independent, so instead of a plain chi-square test we shuffle the sport
    labels *within* each respondent and see how often the shuffled chi-square statistic is
    at least as large as the observed one.
    """
    n_respondents = flag_matrix.shape[0]
    n_flagged = flag_matrix.sum()
    if n_flagged == 0 or n_flagged == flag_matrix.size:
        return float("nan")

    def chi_square(flagged_per_class):
        expected_flagged = n_flagged / 3
        expected_clear = (flag_matrix.size - n_flagged) / 3
        clear_per_class = n_respondents - flagged_per_class
        return float((((flagged_per_class - expected_flagged) ** 2) / expected_flagged +
                      ((clear_per_class - expected_clear) ** 2) / expected_clear).sum())

    observed = chi_square(flag_matrix.sum(axis=0))
    at_least_as_extreme = 0
    for _ in range(n_permutations):
        shuffle_order = np.argsort(rng.random(flag_matrix.shape), axis=1)
        shuffled = np.take_along_axis(flag_matrix, shuffle_order, axis=1)
        at_least_as_extreme += chi_square(shuffled.sum(axis=0)) >= observed - 1e-12
    return (at_least_as_extreme + 1) / (n_permutations + 1)


def class_means_and_gaps(values, labels):
    """Per-class mean/SD of one numeric column plus standardised gaps between classes.

    gap/SD = (difference of two class means) / (pooled within-class SD). Values near or
    above 1 mean the classes overlap little on this feature.
    """
    per_class = {k: (float(values[labels == k].mean()), float(values[labels == k].std()))
                 for k in CLASSES}
    pooled_sd = float(np.sqrt(np.mean([per_class[k][1] ** 2 for k in CLASSES])))
    pair_gaps = {}
    for i, first in enumerate(CLASSES):
        for second in CLASSES[i + 1:]:
            pair_gaps[f"{first}-{second}"] = (per_class[first][0] - per_class[second][0]) / pooled_sd
    best_pair = max(pair_gaps, key=lambda pair: abs(pair_gaps[pair]))
    return {"per_class": per_class, "sd_pool": pooled_sd, "pair_d": pair_gaps,
            "best_pair": best_pair, "best_d": pair_gaps[best_pair]}


# =============================================================================
# 4. Loading and splitting
# =============================================================================
def load_survey(csv_path):
    """Read the course CSV and give the 14 columns short names."""
    survey = pd.read_csv(csv_path)
    assert survey.shape[1] == 14, "expected 14 columns"
    survey.columns = COLUMN_NAMES
    return survey


def split_by_respondent(survey):
    """Shuffle sorted respondent IDs with SEED; first 44 -> validation, next 44 -> test,
    the rest -> training. Returns (training rows, validation IDs, test IDs)."""
    ids = sorted(survey.id.unique())
    shuffled = list(np.random.default_rng(SEED).permutation(ids))
    val_ids = shuffled[:N_VAL_RESPONDENTS]
    test_ids = shuffled[N_VAL_RESPONDENTS:N_VAL_RESPONDENTS + N_TEST_RESPONDENTS]
    train_ids = shuffled[N_VAL_RESPONDENTS + N_TEST_RESPONDENTS:]
    train = survey[survey.id.isin(train_ids)].reset_index(drop=True)
    return train, val_ids, test_ids


def save_id_manifests(out_dir, train_ids, val_ids, test_ids):
    """Write one respondent ID per line for each split."""
    for name, ids in (("train", train_ids), ("val", val_ids), ("test", test_ids)):
        with open(os.path.join(out_dir, f"split_{name}_ids.txt"), "w") as handle:
            handle.write("\n".join(str(int(i)) for i in sorted(ids)) + "\n")


# =============================================================================
# 5. Analysis steps (each returns entries for results.json)
# =============================================================================
def summarise_class_balance(train):
    counts = train.label.value_counts().reindex(CLASSES)
    feature_columns = [c for c in COLUMN_NAMES if c != "id"]
    return {
        "class_counts": {k: int(v) for k, v in counts.items()},
        "baseline_acc": float(counts.max() / len(train)),        # always predict one sport
        "rows_per_resp": sorted(train.groupby("id").size().unique().tolist()),
        "dup_rows_excl_id": int(train.duplicated(subset=feature_columns).sum()),
        "dup_rows_same_id_label": int(train.duplicated(subset=["id", "label"]).sum()),
    }


def add_numeric_columns(train):
    """Make `ease` numeric and add coded Likert columns (strategy_n, injury_n, individual_n)."""
    train = train.copy()
    train["ease"] = pd.to_numeric(train["ease"], errors="coerce")
    for field in LIKERT_FIELDS:
        train[field + "_n"] = train[field].map(lambda x: LIKERT_CODES.get(normalise_text(x), np.nan))
    return train


def summarise_numeric_features(train):
    """Range checks, per-class means/SDs, Likert distributions and 'neutral' shares."""
    likert_columns = [f + "_n" for f in LIKERT_FIELDS]
    per_respondent_variety = train.groupby("id")[likert_columns].nunique()
    return {
        "ease": {"nan": int(train.ease.isna().sum()), "min": float(train.ease.min()),
                 "max": float(train.ease.max()),
                 "out_of_range": int(((train.ease < 0) | (train.ease > 10)).sum()),
                 "n_unique": int(train.ease.nunique()), "median": float(train.ease.median())},
        "likert_unparsed": {f: int(train[f + "_n"].isna().sum()) for f in LIKERT_FIELDS},
        # respondents who gave the same Likert answers for all three sports
        "straightliners": int((per_respondent_variety.max(axis=1) == 1).sum()),
        "numeric": {col: class_means_and_gaps(train[col], train.label) for col in NUMERIC_COLUMNS},
        "neutral_share": {f: {k: float((train.loc[train.label == k, f + "_n"] == 3).mean())
                              for k in CLASSES} for f in LIKERT_FIELDS},
        "likert_dist": {f: train[f + "_n"].value_counts().reindex(range(1, 6), fill_value=0)
                        .astype(int).tolist() for f in LIKERT_FIELDS},
    }


def add_price_columns(train):
    """Parse `pay`, then cap at the training 99th percentile and take log(1 + x)."""
    train = train.copy()
    parsed = train.pay.map(parse_price)
    train["pay_val"] = [value for value, _ in parsed]
    train["pay_status"] = [status for _, status in parsed]
    cap = np.percentile(train.pay_val.dropna(), PRICE_CAP_PERCENTILE)
    train["pay_log"] = np.log1p(train.pay_val.clip(upper=cap))
    return train


def summarise_price(train):
    status_counts = train.pay_status.value_counts()
    parsed = train.pay_val.dropna()
    cap = float(np.percentile(parsed, PRICE_CAP_PERCENTILE))
    return {
        "price_status": {s: int(status_counts.get(s, 0)) for s in
                         ["single", "range", "zero", "ambiguous", "foreign", "qualitative", "blank"]},
        "price": {"n_parsed": int(len(parsed)), "median": float(parsed.median()),
                  "p95": float(np.percentile(parsed, 95)), "p99": cap, "max": float(parsed.max()),
                  "n_above_cap": int((parsed > cap).sum()),
                  "n_unusable": int(train.pay_val.isna().sum()),
                  "skew_raw": float(parsed.skew()),
                  "skew_log": float(np.log1p(parsed.clip(upper=cap)).skew())},
        "pay_n_unique": int(train.pay.map(normalise_text).nunique()),
    }


def summarise_multi_select(train):
    """Prevalence of every option, overall and per sport, plus near-constant options."""
    options, prevalence = {}, {}
    for field in MULTI_SELECT_FIELDS:
        chosen = train[field].map(split_options)
        counts = Counter(option for row in chosen for option in row)
        options[field] = [option for option, _ in counts.most_common()]
        for option in options[field]:
            selected = chosen.map(lambda row, option=option: option in row)
            rates = {k: float(selected[train.label == k].mean()) for k in CLASSES}
            rates["all"] = float(selected.mean())
            prevalence[f"{field}|{option}"] = rates
    spread = lambda rates: max(rates[k] for k in CLASSES) - min(rates[k] for k in CLASSES)
    biggest_gaps = sorted(prevalence.items(), key=lambda item: -spread(item[1]))[:6]
    return {"multi": {
                "options": options,
                "n_options": {f: len(options[f]) for f in MULTI_SELECT_FIELDS},
                "n_combinations": {f: int(train[f].map(normalise_text).nunique())
                                   for f in MULTI_SELECT_FIELDS},
                "prevalence": prevalence},
            "near_constant": {name: r["all"] for name, r in prevalence.items()
                              if r["all"] > NEAR_CONSTANT_HIGH or r["all"] < NEAR_CONSTANT_LOW},
            "multi_top_gaps": [{"opt": name, **{k: r[k] for k in CLASSES}}
                               for name, r in biggest_gaps]}


def tokenise_text_fields(train):
    """For each free-text field: which answers are missing, and the set of words per answer."""
    missing, word_sets = {}, {}
    for field in TEXT_FIELDS:
        answers = train[field].map(normalise_text)
        missing[field] = answers.map(lambda text, field=field: is_missing_answer(field, text))
        word_sets[field] = [set() if is_gone else set(extract_words(text))
                            for text, is_gone in zip(answers, missing[field])]
    return missing, word_sets


def word_share(word_sets, mask, word):
    """Share of the answers selected by `mask` that contain `word`."""
    return float(np.mean([word in words for words, keep in zip(word_sets, mask) if keep]))


def summarise_text(train, missing, word_sets):
    """Missing counts, distinct answers, and the words that best separate each sport."""
    text_stats = {}
    for field in TEXT_FIELDS:
        present = ~missing[field]
        text_stats[field] = {
            "blank": int((train[field].map(normalise_text) == "").sum()),
            "missing": int(missing[field].sum()),
            "n_unique": int(train[field].map(normalise_text)[present].nunique()),
            "mean_words": float(np.mean([len(extract_words(normalise_text(x)))
                                         for x in train[field][present]]))}

    # Cue words: share of non-missing answers (per sport) containing each frequent word.
    cues = {}
    for field in TEXT_FIELDS:
        present = (~missing[field]).to_numpy()
        doc_freq = Counter(w for words, keep in zip(word_sets[field], present) if keep for w in words)
        shares = {}
        for word, count in doc_freq.items():
            if count >= MIN_CUE_DOC_FREQ:
                shares[word] = {k: word_share(word_sets[field], present & (train.label == k).to_numpy(), word)
                                for k in CLASSES}
        cues[field] = {}
        for k in CLASSES:
            # how far ahead of the best other sport is this sport on each word?
            lead = {w: s[k] - max(s[o] for o in CLASSES if o != k) for w, s in shares.items()}
            top_words = sorted(lead, key=lambda w: (-lead[w], w))[:4]   # ties: alphabetical
            cues[field][k] = [{"word": w, **shares[w]} for w in top_words]

    # Cue words quoted in the write-up.
    def named(field, words):
        present = (~missing[field]).to_numpy()
        return {w: {k: word_share(word_sets[field], present & (train.label == k).to_numpy(), w)
                    for k in CLASSES} for w in words}

    return {"text": text_stats, "cues": cues,
            "named_cues": {"colour": named("colour", ["green", "blue", "orange", "red", "brown"]),
                           "song": named("song", ["waka", "take", "rock"])}}


def summarise_tfidf_size(word_sets, n_rows, n_multihot, n_respondents):
    """How many input columns the planned preprocessing creates, and how sparse they are."""
    vocab_sizes, non_zero, cells = {}, 0, 0
    for field in TEXT_FIELDS:
        doc_freq = Counter(w for words in word_sets[field] for w in words)
        vocabulary = sorted((w for w, c in doc_freq.items() if c >= MIN_DOC_FREQ),
                            key=lambda w: (-doc_freq[w], w))[:MAX_VOCAB_PER_FIELD]
        vocab_sizes[field] = len(vocabulary)
        kept = set(vocabulary)
        non_zero += sum(len(words & kept) for words in word_sets[field])
        cells += n_rows * len(vocabulary)
    tfidf = {"vocab": vocab_sizes, "n_words": int(sum(vocab_sizes.values())),
             "zero_frac": float(1 - non_zero / cells), "n_numeric": 5,
             "n_multihot": int(n_multihot), "n_missing_ind": 5}
    tfidf["n_total"] = (tfidf["n_words"] + tfidf["n_numeric"] + tfidf["n_multihot"]
                        + tfidf["n_missing_ind"])
    return {"tfidf": tfidf, "ratio_features_per_resp": tfidf["n_total"] / n_respondents}


def summarise_missingness(train, missing):
    """Missing rate per sport for each field, with a within-respondent permutation test."""
    flags = {field: missing[field].to_numpy() for field in TEXT_FIELDS}
    flags["pay"] = train.pay_val.isna().to_numpy()                  # blank or unparseable
    flags["pay_blank"] = (train.pay_status == "blank").to_numpy()
    # rows sorted by (id, label) so that each reshaped row is one respondent x 3 sports
    row_order = train.assign(_row=np.arange(len(train))).sort_values(["id", "label"])._row.to_numpy()
    rng = np.random.default_rng(SEED)
    summary = {}
    for field, flag in flags.items():
        per_respondent = flag[row_order].astype(int).reshape(-1, 3)
        summary[field] = {
            "rate": {k: float(flag[(train.label == k).to_numpy()].mean()) for k in CLASSES},
            "overall": float(flag.mean()), "count": int(flag.sum()),
            "p": permutation_pvalue(per_respondent, rng)}
    return {"missing": summary}


def summarise_correlations(train):
    columns = ["ease", "strategy_n", "injury_n", "individual_n", "pay_log"]
    corr = train[columns].corr()
    pairs = [(abs(corr.iloc[i, j]), corr.index[i], corr.columns[j], float(corr.iloc[i, j]))
             for i in range(len(corr)) for j in range(i)]
    return {"corr": corr.round(3).to_dict(), "corr_max": list(max(pairs)[1:])}


# =============================================================================
# 6. Tables (plain records; saved as CSV and inside results.json)
# =============================================================================
def build_tables(results):
    """Three small tables used in the report: features, numeric-by-sport, missing-by-sport."""
    n_rows = results["split"]["train_rows"]
    pct = lambda count: 100 * count / n_rows
    ease_missing = pct(results["ease"]["nan"])
    features = [
        {"feature": "ease", "type": "numeric 0–10", "blank_pct": ease_missing,
         "missing_pct": ease_missing, "unique": results["ease"]["n_unique"],
         "representation": "median impute, min-max"},
        {"feature": "strategy, injury, individual", "type": "ordinal (3 items)", "blank_pct": 0.0,
         "missing_pct": 0.0, "unique": 5, "representation": "1–5, min-max"}]
    for field in MULTI_SELECT_FIELDS:
        features.append({"feature": field, "type": "multi-select", "blank_pct": 0.0,
                         "missing_pct": 0.0, "unique": results["multi"]["n_combinations"][field],
                         "representation": f"{results['multi']['n_options'][field]} binary columns"})
    for field in TEXT_FIELDS:
        features.append({"feature": field, "type": "free text",
                         "blank_pct": pct(results["text"][field]["blank"]),
                         "missing_pct": pct(results["text"][field]["missing"]),
                         "unique": results["text"][field]["n_unique"],
                         "representation": "word TF-IDF + missing flag"})
    features.append({"feature": "pay", "type": "number in text",
                     "blank_pct": pct(results["price_status"]["blank"]),
                     "missing_pct": pct(results["price"]["n_unusable"]),
                     "unique": results["pay_n_unique"],
                     "representation": "parse, cap, log1p, flag"})

    numeric = []
    for column in NUMERIC_COLUMNS:
        stats = results["numeric"][column]
        row = {"feature": NUMERIC_LABELS[column], "gap_over_sd": abs(stats["best_d"])}
        for k in CLASSES:
            row[f"{k}_mean"], row[f"{k}_sd"] = stats["per_class"][k]
        numeric.append(row)

    missing = []
    for field, label in [("song", "song"), ("food", "food"), ("colour", "colour"),
                         ("pay", "pay (unusable)")]:
        stats = results["missing"][field]
        missing.append({"field": label, **{f"{k}_pct": 100 * stats["rate"][k] for k in CLASSES},
                        "all_pct": 100 * stats["overall"], "p": stats["p"]})
    return {"features": features, "numeric": numeric, "missing": missing}


def save_tables(tables, out_dir):
    for name, records in tables.items():
        pd.DataFrame(records).to_csv(os.path.join(out_dir, f"table_{name}.csv"), index=False)


# =============================================================================
# 7. Figures
# =============================================================================
def save_figure(fig, out_dir, name, **kwargs):
    for extension in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{name}.{extension}"), dpi=300, **kwargs)
    plt.close(fig)


def plot_distributions(train, results, out_dir):
    """Figure 1: class balance, ease histogram and the three Likert distributions."""
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 1.55),
                             gridspec_kw={"width_ratios": [0.8, 1.25, 1, 1, 1]})
    counts = [results["class_counts"][k] for k in CLASSES]
    axes[0].bar(range(3), counts, color=[CLASS_COLOURS[k] for k in CLASSES])
    axes[0].set_xticks(range(3), CLASSES, rotation=35, ha="right")
    axes[0].set_ylim(0, 260)
    for i, count in enumerate(counts):
        axes[0].text(i, count + 6, count, ha="center", fontsize=6.5)
    axes[0].set_title("Class balance")
    axes[0].set_ylabel("Training rows")

    axes[1].hist(train.ease.dropna(), bins=np.arange(-0.5, 11, 1), color=BAR_COLOUR,
                 edgecolor="white")
    axes[1].set_title("Ease of entry")
    axes[1].set_xlabel("Rating, 0–10")

    titles = {"strategy": "Strategy", "injury": "Injury risk", "individual": "Individual vs team"}
    for axis, field in zip(axes[2:], LIKERT_FIELDS):
        axis.bar(range(1, 6), results["likert_dist"][field], color=BAR_COLOUR)
        axis.set_title(titles[field])
        axis.set_xlabel("Agreement, 1–5")
        axis.set_xticks(range(1, 6))
    fig.tight_layout(pad=0.4, w_pad=0.8)
    save_figure(fig, out_dir, "fig1_distributions")


def plot_predictive(results, out_dir):
    """Figure 2: A) ease by sport, B) Likert items by sport, C) option prevalence heat-map."""
    numeric = results["numeric"]
    fig = plt.figure(figsize=(7.2, 2.95))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.0, 0.95], height_ratios=[1, 1.15],
                            wspace=0.38, hspace=0.55)
    ax_ease = fig.add_subplot(grid[0, 0])
    ax_likert = fig.add_subplot(grid[1, 0])
    ax_heat = fig.add_subplot(grid[:, 1])

    # A: ease, mean +/- SD per sport
    for i, k in enumerate(CLASSES):
        mean, sd = numeric["ease"]["per_class"][k]
        ax_ease.bar(i, mean, yerr=sd, color=CLASS_COLOURS[k], capsize=2, error_kw={"lw": 0.8})
        ax_ease.text(i, 0.35, f"{mean:.2f}", ha="center", va="bottom", fontsize=6.5,
                     color="white", fontweight="bold")
    ax_ease.set_xticks(range(3), CLASSES)
    ax_ease.set_ylim(0, 10)
    ax_ease.set_ylabel("Ease, mean ± SD")
    ax_ease.set_title("A. Ease of entry by sport")

    # B: Likert items, mean +/- SD per sport (dots, because bars would need a zero baseline)
    offset = 0.26
    for i, k in enumerate(CLASSES):
        means = [numeric[f + "_n"]["per_class"][k][0] for f in LIKERT_FIELDS]
        sds = [numeric[f + "_n"]["per_class"][k][1] for f in LIKERT_FIELDS]
        ax_likert.errorbar(np.arange(3) + (i - 1) * offset, means, yerr=sds, fmt="o", ms=3.5,
                           color=CLASS_COLOURS[k], capsize=2, lw=0.9, label=k)
    ax_likert.set_xticks(range(3), ["Strategy", "Injury risk", "Individual\nvs team"])
    ax_likert.set_xlim(-0.6, 2.6)
    ax_likert.set_ylim(0.5, 5.5)
    ax_likert.set_yticks(range(1, 6))
    ax_likert.set_ylabel("Agreement, mean ± SD")
    ax_likert.set_title("B. Agreement items by sport")
    ax_likert.grid(axis="y", lw=0.3, alpha=0.5)
    handles, labels = ax_likert.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=6.5, ncol=3, loc="lower left",
               bbox_to_anchor=(0.07, -0.045), handletextpad=0.2, columnspacing=1.0)

    # C: heat-map, one row per option, one column per sport
    row_labels, rows = [], []
    for field in MULTI_SELECT_FIELDS:
        for option in results["multi"]["options"][field]:
            rates = results["multi"]["prevalence"][f"{field}|{option}"]
            row_labels.append(SHORT_OPTION_LABELS.get(option, option))
            rows.append([rates[k] for k in CLASSES])
    rows = np.array(rows)
    ax_heat.imshow(rows, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax_heat.set_xticks(range(3), ["Base-\nball", "Basket-\nball", "Soccer"])
    ax_heat.set_yticks(range(len(row_labels)), row_labels)
    for i in range(rows.shape[0]):
        for j in range(3):
            ax_heat.text(j, i, f"{100 * rows[i, j]:.0f}", ha="center", va="center", fontsize=5.8,
                         color="white" if rows[i, j] > 0.6 else "black")
    group_sizes = [len(results["multi"]["options"][f]) for f in MULTI_SELECT_FIELDS]
    for boundary in np.cumsum(group_sizes)[:-1]:
        ax_heat.axhline(boundary - 0.5, color="black", lw=0.8)
    ax_heat.tick_params(length=0)
    for spine in ax_heat.spines.values():
        spine.set_visible(False)
    ax_heat.set_title("C. % of rows selecting each option")
    first_row = 0
    for field, size in zip(MULTI_SELECT_FIELDS, group_sizes):
        ax_heat.text(3.0, first_row + (size - 1) / 2,
                     {"where": "Where", "seasons": "Season", "music": "Music"}[field],
                     rotation=-90, va="center", ha="left", fontsize=6.5, fontweight="bold")
        first_row += size
    save_figure(fig, out_dir, "fig2_predictive", bbox_inches="tight")


# =============================================================================
# 8. Main
# =============================================================================
def print_summary(results):
    """Short console summary so a reader can sanity-check the run."""
    split = results["split"]
    print(f"Respondents: {split['train']} train / {split['val']} validation / "
          f"{split['test']} internal test (seed {split['seed']}); training rows = {split['train_rows']}")
    print("Class counts (train):", results["class_counts"],
          f"-> constant-class baseline {100 * results['baseline_acc']:.1f}%")
    print("Missing % (train):", {f: round(100 * results["missing"][f]["overall"], 1)
                                 for f in ["song", "food", "colour", "pay"]})
    print("Price status:", results["price_status"])
    print(f"Input columns after preprocessing: {results['tfidf']['n_total']} "
          f"for {split['train']} respondents")
    print("Largest numeric correlation:", results["corr_max"])


def main(csv_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    survey = load_survey(csv_path)
    results = {"n_rows_all": int(len(survey)), "n_resp_all": int(survey.id.nunique())}

    # --- split first; from here on only TRAINING rows are visible --------------------
    train, val_ids, test_ids = split_by_respondent(survey)
    train_ids = train.id.unique()
    save_id_manifests(out_dir, train_ids, val_ids, test_ids)
    del survey
    results["split"] = {"seed": SEED, "train": len(train_ids), "val": len(val_ids),
                        "test": len(test_ids), "train_rows": int(len(train)),
                        "val_rows": N_VAL_RESPONDENTS * 3, "test_rows": N_TEST_RESPONDENTS * 3}

    # --- analysis steps ----------------------------------------------------------------
    train = add_price_columns(add_numeric_columns(train))
    results.update(summarise_class_balance(train))
    results.update(summarise_numeric_features(train))
    results.update(summarise_price(train))
    results.update(summarise_multi_select(train))
    missing, word_sets = tokenise_text_fields(train)
    results.update(summarise_text(train, missing, word_sets))
    n_multihot = sum(len(v) for v in results["multi"]["options"].values())
    results.update(summarise_tfidf_size(word_sets, len(train), n_multihot, len(train_ids)))
    results.update(summarise_missingness(train, missing))
    results.update(summarise_correlations(train))
    results["tables"] = build_tables(results)

    # --- outputs -----------------------------------------------------------------------
    with open(os.path.join(out_dir, "results.json"), "w") as handle:
        json.dump(results, handle, indent=1, default=float)
    save_tables(results["tables"], out_dir)
    prevalence_rows = [{"field": name.split("|")[0], "option": name.split("|")[1], **rates}
                       for name, rates in results["multi"]["prevalence"].items()]
    pd.DataFrame(prevalence_rows).to_csv(
        os.path.join(out_dir, "multiselect_prevalence_by_class.csv"), index=False)
    plot_distributions(train, results, out_dir)
    plot_predictive(results, out_dir)
    print_summary(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CSC311 proposal: data exploration (train only)")
    parser.add_argument("csv_path", help="path to csc311_project_training_202609.csv")
    parser.add_argument("out_dir", nargs="?", default="de_out", help="output folder")
    args = parser.parse_args()
    main(args.csv_path, args.out_dir)
