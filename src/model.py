"""Logistic regression by gradient descent, plus classification metrics.

Everything is implemented from scratch with NumPy: the optimiser, the
class-weighted loss and ROC-AUC (via the Mann-Whitney rank statistic).
"""
from __future__ import annotations

import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


class StandardScaler:
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_, self.scale_ = X.mean(axis=0), X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class LogisticRegressionGD:
    """Full-batch gradient descent on a class-weighted log loss.

    With ``class_weight='balanced'`` each class contributes equally to the
    loss regardless of its frequency, which matters when a minority of
    customers churn (35% in this synthetic data): an unweighted model can look accurate by rarely
    predicting churn.
    """

    def __init__(self, lr=0.15, epochs=600, l2=1e-3, class_weight="balanced"):
        if class_weight not in (None, "balanced"):
            raise ValueError("class_weight must be None or 'balanced'")
        self.lr, self.epochs, self.l2 = lr, epochs, l2
        self.class_weight = class_weight

    def _sample_weights(self, y):
        if self.class_weight is None:
            return np.ones_like(y, dtype=float)
        n, n_pos = len(y), float(y.sum())
        n_neg = n - n_pos
        if n_pos == 0 or n_neg == 0:
            raise ValueError("both classes must be present")
        return np.where(y == 1, n / (2 * n_pos), n / (2 * n_neg))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        weights = self._sample_weights(y)
        self.coef_ = np.zeros(X.shape[1])
        self.intercept_ = 0.0
        self.loss_history_ = []
        for _ in range(self.epochs):
            p = sigmoid(X @ self.coef_ + self.intercept_)
            error = weights * (p - y)
            grad_w = X.T @ error / weights.sum() + self.l2 * self.coef_
            grad_b = error.sum() / weights.sum()
            self.coef_ -= self.lr * grad_w
            self.intercept_ -= self.lr * grad_b
            eps = 1e-12
            loss = -np.sum(weights * (y * np.log(p + eps)
                                       + (1 - y) * np.log(1 - p + eps))) / weights.sum()
            self.loss_history_.append(float(loss))
        return self

    def predict_proba(self, X):
        return sigmoid(np.asarray(X, dtype=float) @ self.coef_ + self.intercept_)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


def roc_auc(y_true, scores) -> float:
    """ROC-AUC via ranks (Mann-Whitney U), handling ties by average rank."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUC needs both classes")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):  # average ranks within tied groups
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    rank_sum_pos = ranks[y_true == 1].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def confusion_counts(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "tp": int(((y_true == 1) & (y_pred == 1)).sum()),
        "fp": int(((y_true == 0) & (y_pred == 1)).sum()),
        "tn": int(((y_true == 0) & (y_pred == 0)).sum()),
        "fn": int(((y_true == 1) & (y_pred == 0)).sum()),
    }


def classification_metrics(y_true, scores, threshold=0.5) -> dict:
    y_pred = (np.asarray(scores) >= threshold).astype(int)
    c = confusion_counts(y_true, y_pred)
    precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": threshold,
        "roc_auc": round(roc_auc(y_true, scores), 4),
        "accuracy": round((c["tp"] + c["tn"]) / len(y_true), 4),
        "precision": round(precision, 4), "recall": round(recall, 4),
        "f1": round(f1, 4), "confusion": c,
    }
