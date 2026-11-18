"""Make the 5 grouped CV folds over the 202 training respondents -> folds.json."""
import json

import numpy as np
import pandas as pd

SEED, K = 311, 5
df = pd.read_csv("csc311_project_training_202609.csv")
df = df.rename(columns={df.columns[0]: "id", df.columns[-1]: "label"})
train_ids = sorted(int(i) for i in open("splits/split_train_ids.txt").read().split())
assert len(train_ids) == 202
shuffled = np.random.default_rng(SEED).permutation(train_ids)
folds = {k: sorted(int(i) for i in g) for k, g in enumerate(np.array_split(shuffled, K))}

seen = [i for g in folds.values() for i in g]
assert len(seen) == len(set(seen)) == 202 and set(seen) == set(train_ids), "respondent overlap"
rows = df[df.id.isin(train_ids)]
assert len(rows) == 606
for k, g in folds.items():
    counts = rows[rows.id.isin(g)].label.value_counts()
    assert counts.nunique() == 1 and len(counts) == 3, f"fold {k} unbalanced: {counts.to_dict()}"
    print(k, len(g), "respondents", counts.to_dict())
json.dump(folds, open("folds.json", "w"), indent=1)
