"""Pooled held-out confusion matrix + per-class precision/recall for the best config (training folds only)."""
import json

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from preprocess import Preprocessor
from softmax.tune_softmax import CLASSES, fit_checked, load_df

cfg = json.load(open("softmax/results/softmax_best_config.json"))
folds = {int(k): v for k, v in json.load(open("folds.json")).items()}
df = load_df([i for v in folds.values() for i in v])
y, pred = [], []
for held in folds.values():
    m = df.id.isin(held)
    pp = Preprocessor(cfg["text_mode"])
    clf, _ = fit_checked(pp, df[~m], cfg["C"])
    y += list(df[m].label); pred += list(clf.predict(pp.transform(df[m])))
cm = pd.DataFrame(confusion_matrix(y, pred, labels=CLASSES), index=CLASSES, columns=CLASSES)
cm.to_csv("softmax/results/softmax_confusion.csv")
print("rows=true, cols=pred\n", cm, "\n", classification_report(y, pred, labels=CLASSES, digits=3))
