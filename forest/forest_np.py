"""numpy-only random forest inference (no sklearn), for pred.py.

The exported forest is a set of flat arrays covering all trees (see forest/export_forest.py):
    roots       (T,)    index of each tree's root node
    feature     (N,)    feature column tested at each node, -1 at leaves
    threshold   (N,)    split threshold (float64): go left if x[feature] <= threshold
    left, right (N,)    global child indices, -1 at leaves
    value       (N, K)  class proportions at each node (only leaves are used)
    classes     (K,)    label strings, in the column order of `value`

Matching sklearn exactly:
  * sklearn casts X to float32 before walking the trees, then compares that float32 value
    with a float64 threshold. We do the same cast; numpy promotes to float64 for the compare.
  * RandomForestClassifier.predict_proba adds the per-tree probabilities in tree order, then
    divides by the number of trees; predict takes the first argmax. We do the same.
"""
import numpy as np

KEYS = ("roots", "feature", "threshold", "left", "right", "value", "classes")


def load_params(path):
    """Read the exported .npz into a plain dict of numpy arrays."""
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in KEYS}


def apply_np(params, X):
    """Leaf index reached in every tree: array of shape (n_rows, n_trees)."""
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError("X must be a finite 2-D matrix")
    feature, threshold = params["feature"], params["threshold"]
    left, right = params["left"], params["right"]
    node = np.tile(params["roots"], (X.shape[0], 1))
    rows = np.arange(X.shape[0])[:, None]
    while True:
        f = feature[node]
        internal = f >= 0
        if not internal.any():
            return node
        x = X[rows, np.where(internal, f, 0)]
        child = np.where(x <= threshold[node], left[node], right[node])
        node = np.where(internal, child, node)


def predict_proba_np(params, X):
    """Average of the per-tree class proportions, summed in tree order like sklearn."""
    leaves = apply_np(params, X)
    value = params["value"]
    proba = np.zeros((leaves.shape[0], value.shape[1]))
    for t in range(leaves.shape[1]):
        proba += value[leaves[:, t]]
    return proba / leaves.shape[1]


def predict_np(params, X):
    """Predicted label strings."""
    return np.asarray(params["classes"])[np.argmax(predict_proba_np(params, X), axis=1)]
