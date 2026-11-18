"""numpy-only softmax inference."""
import numpy as np


def _logits(params, X):
    return X @ params["W"].T + params["b"]


def predict_np(params, X):
    return np.asarray(params["classes"])[np.argmax(_logits(params, X), axis=1)]


def predict_proba_np(params, X):
    z = _logits(params, X)
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)
