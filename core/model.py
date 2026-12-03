"""MLP model: preprocessing, training, JSON export and a reference forward pass.

The exported JSON (format "hafiye-mlp-v2") is what hafiye embeds as
defaultconfigs/configs/model.json. Its Go counterpart is scanner/util/nn.go.

Inference pipeline (identical in Go):
    x = features(value) + context(identifier, line, path)
    x[i] = log1p(x[i])            for i in log1p_features
    x    = (x - mean) / std
    for layer in layers:
        x = activation(W @ x + b)  # W is [out][in]
    probability_of_secret = x[0]
"""

import json
from datetime import datetime, timezone

import numpy as np

from .features import FEATURE_COLUMNS

FORMAT = "hafiye-mlp-v2"

# Heavy-tailed count features are squashed before standardization.
LOG1P_FEATURES = [
    "len",
    "longest_same_char_run",
    "dot_chain_depth",
    "dash_chain_depth",
    "underscore_chain_depth",
    "op_count",
]

_SKLEARN_ACTIVATIONS = {"relu": "relu", "tanh": "tanh", "logistic": "sigmoid", "identity": "identity"}


class Preprocessor:
    def __init__(self, log1p_features=None):
        self.log1p_features = list(log1p_features if log1p_features is not None else LOG1P_FEATURES)
        self._mask = np.array([c in self.log1p_features for c in FEATURE_COLUMNS])
        self.mean = None
        self.std = None

    def _log(self, X):
        X = np.array(X, dtype=np.float64, copy=True)
        X[:, self._mask] = np.log1p(X[:, self._mask])
        return X

    def fit(self, X):
        Xl = self._log(X)
        self.mean = Xl.mean(axis=0)
        std = Xl.std(axis=0)
        std[std < 1e-12] = 1.0  # constant columns pass through unscaled
        self.std = std
        return self

    def transform(self, X):
        return (self._log(X) - self.mean) / self.std


def train_mlp(X, y, hidden, alpha, max_iter, seed, sample_weight=None):
    from sklearn.neural_network import MLPClassifier

    clf = MLPClassifier(
        hidden_layer_sizes=tuple(hidden),
        activation="relu",
        solver="adam",
        alpha=alpha,
        learning_rate_init=1e-3,
        max_iter=max_iter,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=30,
        random_state=seed,
    )
    clf.fit(X, y, sample_weight=sample_weight)
    return clf


def to_model_dict(clf, prep: Preprocessor, metadata=None) -> dict:
    if list(clf.classes_) != [0, 1]:
        raise ValueError(f"expected binary classes [0, 1], got {list(clf.classes_)}")
    hidden_act = _SKLEARN_ACTIVATIONS[clf.activation]
    out_act = _SKLEARN_ACTIVATIONS[clf.out_activation_]
    n = len(clf.coefs_)
    layers = []
    for i, (W, b) in enumerate(zip(clf.coefs_, clf.intercepts_)):
        layers.append({
            "weights": W.T.tolist(),  # sklearn stores [in][out]; export [out][in]
            "bias": b.tolist(),
            "activation": out_act if i == n - 1 else hidden_act,
        })
    return {
        "format": FORMAT,
        "feature_columns": FEATURE_COLUMNS,
        "log1p_features": prep.log1p_features,
        "mean": prep.mean.tolist(),
        "std": prep.std.tolist(),
        "layers": layers,
        "metadata": {
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **(metadata or {}),
        },
    }


def save_model(model: dict, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(model, f, indent=2)
        f.write("\n")


def load_model(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    if m.get("format") != FORMAT:
        raise ValueError(f"unsupported model format {m.get('format')!r}, expected {FORMAT!r}")
    if m.get("feature_columns") != FEATURE_COLUMNS:
        raise ValueError("model feature_columns do not match core.features.FEATURE_COLUMNS")
    return m


def _activate(name, x):
    if name == "relu":
        return np.maximum(x, 0.0)
    if name == "tanh":
        return np.tanh(x)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-x))
    if name == "identity":
        return x
    raise ValueError(f"unknown activation {name!r}")


def predict_proba(model: dict, feats) -> np.ndarray:
    """Reference forward pass over a batch of raw feature vectors.
    Returns P(secret) per row."""
    X = np.atleast_2d(np.asarray(feats, dtype=np.float64)).copy()
    mask = np.array([c in model["log1p_features"] for c in FEATURE_COLUMNS])
    X[:, mask] = np.log1p(X[:, mask])
    X = (X - np.asarray(model["mean"])) / np.asarray(model["std"])
    for layer in model["layers"]:
        X = _activate(layer["activation"], X @ np.asarray(layer["weights"]).T + np.asarray(layer["bias"]))
    return X[:, 0]
