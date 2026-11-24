"""Numpy-only inference for exported sklearn ComplementNB feature scores.

Multiclass ComplementNB uses X @ feature_log_prob_.T, without class priors.
These are complement weights, not Bernoulli word probabilities. Pick argmax.
"""
import numpy as np


def _scores(params, X):
    X = np.asarray(X, dtype=float)
    weights = np.asarray(params['feature_scores'], dtype=float)
    classes = np.asarray(params['classes'])
    if X.ndim != 2 or weights.ndim != 2 or X.shape[1] != weights.shape[1]:
        raise ValueError('X must be a 2D matrix with the exported feature count')
    if classes.ndim != 1 or len(classes) != weights.shape[0] or not len(classes):
        raise ValueError('class order does not match score rows')
    if not np.isfinite(X).all() or not np.isfinite(weights).all():
        raise ValueError('non-finite model parameters or features')
    if (X < 0).any():
        raise ValueError('Complement NB requires nonnegative features')
    scores = X @ weights.T
    if len(classes) == 1:
        scores += np.asarray(params['class_log_prior'], dtype=float)
    return scores


def predict_np(params, X):
    """Return class strings in input-row order, including empty input."""
    return np.asarray(params['classes'])[_scores(params, X).argmax(axis=1)]


def predict_proba_np(params, X):
    """Match sklearn normalization; these scores are not calibrated probabilities."""
    z = _scores(params, X)
    z = z - z.max(axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / exp_z.sum(axis=1, keepdims=True)


def load_params(path):
    with np.load(path, allow_pickle=False) as saved:
        return {k: saved[k].copy() for k in saved.files}
