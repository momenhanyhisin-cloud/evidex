"""Hand-written logistic regression in numpy.

No sklearn, no scipy. Binary logistic regression with L2 regularisation and
optional class weights; a one-vs-rest wrapper turns it into a 4-class model.

The gradient is derived by hand:

    L = sum_i s_i * CE(p_i, y_i) / sum_i s_i + lam/2 * ||w||^2
    dL/dw = X^T (s * (p - y)) / sum(s) + lam * w
    dL/db = sum(s * (p - y)) / sum(s)

A numerical gradient check lives in tests/test_model.py and must stay below
1e-6 relative error. "I derived the gradient myself" is only worth something if
that test exists.
"""

from __future__ import annotations

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -60.0, 60.0)          # avoids overflow; clip is monotone
    return 1.0 / (1.0 + np.exp(-z))


class StandardScaler:
    """Z-score scaler. Must be fitted on the training fold only."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        std[std == 0.0] = 1.0            # a constant column stays constant
        self.std_ = std
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("scaler not fitted")
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def binary_loss(X, y, w, b, lam=0.0, sample_weight=None) -> float:
    p = sigmoid(X @ w + b)
    eps = 1e-12
    ce = -(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
    if sample_weight is None:
        data_loss = float(np.mean(ce))
    else:
        sw = np.asarray(sample_weight, dtype=float)
        data_loss = float(np.sum(sw * ce) / np.sum(sw))
    return data_loss + 0.5 * lam * float(np.sum(w * w))


def binary_gradients(X, y, w, b, lam=0.0, sample_weight=None):
    """Analytic gradients of binary_loss."""
    p = sigmoid(X @ w + b)
    r = p - y
    if sample_weight is None:
        gw = X.T @ r / len(y)
        gb = float(np.mean(r))
    else:
        sw = np.asarray(sample_weight, dtype=float)
        denom = float(np.sum(sw))
        gw = X.T @ (sw * r) / denom
        gb = float(np.sum(sw * r) / denom)
    return gw + lam * w, gb


def fit_logistic(
    X: np.ndarray,
    y: np.ndarray,
    lam: float = 0.01,
    lr: float = 0.5,
    epochs: int = 800,
    class_weight: dict[int, float] | None = None,
    record_losses: bool = False,
    tol: float = 1e-10,
):
    """Full-batch gradient descent with momentum.

    Returns (w, b, losses). `losses` is empty unless record_losses=True.
    """
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    vw = np.zeros(d)
    vb = 0.0
    momentum = 0.9

    if class_weight is None:
        sw = None
    else:
        sw = np.array([class_weight.get(int(label), 1.0) for label in y], dtype=float)

    losses: list[float] = []
    prev = None
    for _ in range(epochs):
        gw, gb = binary_gradients(X, y, w, b, lam, sw)
        vw = momentum * vw - lr * gw
        vb = momentum * vb - lr * gb
        w = w + vw
        b = b + vb

        if record_losses:
            losses.append(binary_loss(X, y, w, b, lam, sw))
            if prev is not None and abs(losses[-1] - prev) < tol:
                break
            prev = losses[-1]

    return w, b, losses


class OvRLogistic:
    """One-vs-rest wrapper: one binary model per class."""

    def __init__(self, lam: float = 0.01, lr: float = 0.5, epochs: int = 800,
                 class_weight: dict[int, float] | None = None):
        self.lam = lam
        self.lr = lr
        self.epochs = epochs
        self.class_weight = class_weight
        self.classes_: list[int] = []
        self.coef_: np.ndarray | None = None
        self.intercept_: np.ndarray | None = None
        self.losses_: list[list[float]] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OvRLogistic":
        self.classes_ = sorted(set(int(v) for v in y))
        coefs, intercepts, all_losses = [], [], []
        for cls in self.classes_:
            binary_y = (y == cls).astype(float)
            w, b, losses = fit_logistic(
                X, binary_y, lam=self.lam, lr=self.lr, epochs=self.epochs,
                class_weight=self.class_weight, record_losses=True,
            )
            coefs.append(w)
            intercepts.append(b)
            all_losses.append(losses)
        self.coef_ = np.vstack(coefs)
        self.intercept_ = np.array(intercepts, dtype=float)
        self.losses_ = all_losses
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("model not fitted")
        return X @ self.coef_.T + self.intercept_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Normalised OvR scores. Not a softmax: the four columns are fitted
        independently, so a normalised sum is a convenience, not a distribution."""
        z = self.decision_function(X)
        p = sigmoid(z)
        denom = p.sum(axis=1, keepdims=True)
        denom[denom == 0.0] = 1.0
        return p / denom

    def predict(self, X: np.ndarray) -> np.ndarray:
        idx = np.argmax(self.decision_function(X), axis=1)
        return np.array([self.classes_[i] for i in idx])
