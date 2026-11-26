"""Shared survey preprocessor for CSC311 (Role 2).

numpy + pandas + stdlib only, so pred.py can import it. Cleaning helpers
(normalise_text ... parse_price) match de_analysis.py without importing that
module (which would pull in matplotlib).

API: fit(df), transform(df) -> ndarray, save(path), load(path).
Fit statistics on fold-train / train rows only; transform applies them unchanged.

Column layout (fixed order; do not reorder without re-exporting model weights):
  5 numeric  : ease, strategy, injury, individual, pay_log  (median-imputed, min-max)
  multi-hot  : where, seasons, music options learned at fit
  TF-IDF     : food, colour, song, feel  (per-field L2-normalised; unigram or +bigram)
  5 flags    : missing food, colour, song, feel, pay
`id` and `label` are never features. Unseen options/words map to 0.
"""
import json
import re
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd

# ---- copied from de_analysis.py -------------------------------------------------------------
PRICE_CAP_PERCENTILE = 99
MIN_DOC_FREQ = 2
MAX_VOCAB_PER_FIELD = 500
COLUMN_NAMES = ["id", "ease", "strategy", "injury", "individual", "where", "seasons",
                "music", "food", "colour", "song", "feel", "pay", "label"]
# Official training CSV headers (same order as COLUMN_NAMES). Used to rename by name
# so id/label can be dropped independently without shifting features.
TRAINING_HEADERS = [
    "id",
    "How easy do you think it would be for someone with no prior experience to start playing this sport recreationally? Rate it on a scale from 0 to 10, where 0 means extremely difficult and 10 means extremely easy.",
    "Success in this sport depends heavily on strategy and planning.",
    "Players must be comfortable with a high risk of injury.",
    "Individual brilliance can outweigh teamwork in this sport.",
    "Where might you play this sport?",
    "During which seasons would you be most likely to play this sport recreationally in Toronto?",
    "What types of music do you most associate with this sport?",
    "What foods and drinks do you associate with watching this sport in the place or culture you know best?",
    "What colour do you associate with this sport?",
    "Which song do you associate with this sport?",
    "How do you feel when you watch this sport?",
    "How much would you be willing to pay for a decent seat at a professional competition of this sport?",
    "label",
]
LIKERT_CODES = {"strongly disagree": 1, "disagree": 2, "neutral": 3, "agree": 4,
                "strongly agree": 5}
LIKERT_FIELDS = ["strategy", "injury", "individual"]
MULTI_SELECT_FIELDS = ["where", "seasons", "music"]
TEXT_FIELDS = ["food", "colour", "song", "feel"]
FEATURE_COLUMNS = COLUMN_NAMES[1:13]  # ease … pay (id/label never required)


def normalise_text(value):
    """Unicode-normalise, drop non-breaking spaces, collapse whitespace, lower-case.
    Missing cells (NaN/None) become the empty string."""
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKC", str(value)).replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip().lower()


_BLANK_MARKERS = r"n/?a|na|-+|null|nan"
_NON_ANSWERS = (r"none|nothing|nil|no|nope|no idea|unsure|not sure|idk|i don'?t know"
                r"(?: any)?(?: songs?)?|don'?t know|don'?t have|no choice")
MISSING_PATTERNS = {
    "song": re.compile(rf"^(?:{_BLANK_MARKERS}|{_NON_ANSWERS}|no particular songs?|\[[^\]]*\])\.?$"),
    "colour": re.compile(rf"^(?:{_BLANK_MARKERS}|{_NON_ANSWERS}|no particular colou?rs?)\.?$"),
    "food": re.compile(rf"^(?:{_BLANK_MARKERS}|{_NON_ANSWERS})\.?$"),
    "feel": re.compile(rf"^(?:{_BLANK_MARKERS})\.?$"),
}
REDACTED_ONLY = re.compile(r"^\[[^\]]*\]\.?$")  # a lone [redaction] is missing in every field


def is_missing_answer(field, text):
    """True if a normalised answer is empty or a non-answer for this field."""
    return text == "" or bool(MISSING_PATTERNS[field].match(text)) or bool(REDACTED_ONLY.match(text))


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
    """Turn a typed price into (value, status). A range becomes its midpoint; unusable -> NaN."""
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


def split_options(cell):
    if pd.isna(cell):
        return set()
    return {part.strip() for part in str(cell).split(",") if part.strip()}
# ---------------------------------------------------------------------------------------------


def _short_names(df):
    """Map to short feature names. id and label are optional.

    Accepts short aliases (ease…pay) or the official long training headers.
    Renames by header text, never by column position, so dropping id and/or
    label cannot shift features.
    """
    if set(FEATURE_COLUMNS) <= set(df.columns):
        return df
    rename = {long: short for long, short in zip(TRAINING_HEADERS, COLUMN_NAMES)
              if long in df.columns}
    if rename:
        df = df.rename(columns=rename)
    missing = set(FEATURE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"missing required feature columns: {sorted(missing)}")
    return df


def _terms(words, mode):
    out = list(words)
    if mode == "unigram+bigram":
        out += [f"{a} {b}" for a, b in zip(words, words[1:])]
    return out


def _minmax(x, lo, hi):
    span = np.asarray(hi - lo, float)
    return np.clip((x - lo) / np.where(span > 0, span, 1.0), 0.0, 1.0)


def _n_features_from_params(p):
    n_num = 5  # ease + 3 Likert + pay
    n_multi = sum(len(p["options"][f]) for f in MULTI_SELECT_FIELDS)
    n_words = sum(len(p["vocab"][f]) for f in TEXT_FIELDS)
    n_flags = 5  # food, colour, song, feel, pay
    return n_num + n_multi + n_words + n_flags


class Preprocessor:
    def __init__(self, text_mode="unigram"):
        assert text_mode in ("unigram", "unigram+bigram")
        self.text_mode = text_mode
        self.p = None  # fitted parameters (JSON-serialisable)

    @property
    def n_features(self):
        assert self.p is not None, "fit or load first"
        return _n_features_from_params(self.p)

    # -- raw column extraction -------------------------------------------------------------
    def _numeric(self, df):
        cols = [pd.to_numeric(df["ease"], errors="coerce")]
        cols += [df[f].map(lambda x: LIKERT_CODES.get(normalise_text(x), np.nan)) for f in LIKERT_FIELDS]
        return np.column_stack([c.to_numpy(float) for c in cols])

    def _pay(self, df):
        return df["pay"].map(lambda x: parse_price(x)[0]).to_numpy(float)

    def _text(self, df, field):
        """Per row: None if missing, else the list of terms."""
        out = []
        for raw in df[field]:
            text = normalise_text(raw)
            out.append(None if is_missing_answer(field, text)
                       else _terms(extract_words(text), self.text_mode))
        return out

    # -- API -------------------------------------------------------------------------------
    def fit(self, df):
        df = _short_names(df)
        num, pay = self._numeric(df), self._pay(df)
        p = {"text_mode": self.text_mode}
        p["num_median"] = np.nanmedian(num, axis=0).tolist()
        filled = np.where(np.isnan(num), np.array(p["num_median"]), num)
        p["num_min"], p["num_max"] = filled.min(axis=0).tolist(), filled.max(axis=0).tolist()
        usable = pay[~np.isnan(pay)]
        if len(usable) == 0:
            raise ValueError("no parseable pay values in fit data")
        p["pay_cap"] = float(np.percentile(usable, PRICE_CAP_PERCENTILE))
        logp = np.log1p(np.minimum(pay, p["pay_cap"]))
        p["pay_median"] = float(np.nanmedian(logp))
        logp = np.where(np.isnan(logp), p["pay_median"], logp)
        p["pay_min"], p["pay_max"] = float(logp.min()), float(logp.max())
        p["options"] = {f: sorted(set().union(*df[f].map(split_options))) for f in MULTI_SELECT_FIELDS}
        p["vocab"], p["idf"] = {}, {}
        for f in TEXT_FIELDS:
            docs = [t for t in self._text(df, f) if t is not None]
            dfreq = Counter(w for t in docs for w in set(t))
            vocab = sorted((w for w, c in dfreq.items() if c >= MIN_DOC_FREQ),
                           key=lambda w: (-dfreq[w], w))[:MAX_VOCAB_PER_FIELD]
            p["vocab"][f] = vocab
            n = len(docs)
            p["idf"][f] = [float(np.log((1 + n) / (1 + dfreq[w])) + 1) for w in vocab]
        self.p = p
        return self

    def transform(self, df):
        assert self.p is not None, "fit or load first"
        p, df = self.p, _short_names(df)
        blocks = []
        num = self._numeric(df)
        num = np.where(np.isnan(num), np.array(p["num_median"]), num)
        blocks.append(_minmax(num, np.array(p["num_min"]), np.array(p["num_max"])))
        pay = self._pay(df)
        pay_missing = np.isnan(pay)
        logp = np.log1p(np.minimum(pay, p["pay_cap"]))
        logp = np.where(pay_missing, p["pay_median"], logp)
        blocks.append(_minmax(logp, p["pay_min"], p["pay_max"])[:, None])
        for f in MULTI_SELECT_FIELDS:
            chosen = df[f].map(split_options)
            blocks.append(np.array([[o in c for o in p["options"][f]] for c in chosen], float)
                          .reshape(len(df), len(p["options"][f])))
        flags = []
        for f in TEXT_FIELDS:
            docs, vocab = self._text(df, f), {w: i for i, w in enumerate(p["vocab"][f])}
            X = np.zeros((len(df), len(vocab)))
            for r, terms in enumerate(docs):
                for w, c in Counter(terms or []).items():
                    if w in vocab:
                        X[r, vocab[w]] = (1 + np.log(c)) * p["idf"][f][vocab[w]]
            norm = np.linalg.norm(X, axis=1, keepdims=True)
            blocks.append(X / np.where(norm > 0, norm, 1.0))
            flags.append([t is None for t in docs])
        flags.append(pay_missing)
        blocks.append(np.array(flags, float).T)
        out = np.hstack(blocks)
        if not np.isfinite(out).all():
            raise ValueError("non-finite values in preprocessed features")
        return out

    def save(self, path):
        with open(path, "w") as fh:
            json.dump(self.p, fh)

    def load(self, path):
        with open(path) as fh:
            self.p = json.load(fh)
        self.text_mode = self.p["text_mode"]
        return self
