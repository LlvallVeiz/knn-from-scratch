"""K-nearest-neighbors classifier and regressor, from scratch.

The whole "model" is the stored training set (lazy / instance-based
learning): fit() only validates and remembers the data, and all the
work -- distances, neighbor search, voting -- happens at predict time.

Deterministic tie-breaking (documented because libraries differ here):
  * Neighbors are ordered by (distance, training index), so equal
    distances resolve to the earlier training row.
  * Classification votes: highest total weight wins; ties go to the
    class whose nearest neighbor is closest; remaining ties go to the
    smallest label (labels are compared as strings for ordering).
  * Distance weights are 1/d. If any neighbor is at distance exactly
    0, only the zero-distance neighbors vote (weight 1 each) -- the
    standard way to avoid infinite weights.
"""
from __future__ import annotations

import numpy as np

from .distances import METRICS, pairwise_distances


class _BaseKNN:
    def __init__(self, k: int = 5, weights: str = "uniform",
                 metric: str = "euclidean", p: float = 2.0):
        if not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}")
        if p <= 0:
            raise ValueError("p must be positive")
        self.k = k
        self.weights = weights
        self.metric = metric
        self.p = p

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or len(X) == 0:
            raise ValueError("X must be a non-empty 2-D array")
        if len(y) != len(X):
            raise ValueError(f"len(y)={len(y)} != len(X)={len(X)}")
        if self.k > len(X):
            raise ValueError(f"k={self.k} exceeds n_train={len(X)}")
        self.X_ = X
        self.y_ = y
        self.n_features_ = X.shape[1]
        return self

    def _check_query(self, Q):
        if not hasattr(self, "X_"):
            raise RuntimeError("model is not fitted yet")
        Q = np.asarray(Q, dtype=float)
        if Q.ndim == 1:
            Q = Q.reshape(1, -1)
        if Q.ndim != 2 or Q.shape[1] != self.n_features_:
            raise ValueError(f"expected (*, {self.n_features_}), got {Q.shape}")
        return Q

    def kneighbors(self, Q):
        """Return (distances, indices), each shape (n_query, k),
        ordered by (distance, training index) per query."""
        Q = self._check_query(Q)
        D = pairwise_distances(self.X_, Q, metric=self.metric, p=self.p)
        # lexsort keys are applied last-first: primary distance,
        # secondary training index -> fully deterministic order.
        base = np.arange(len(self.X_))
        idx = np.empty((len(Q), self.k), dtype=int)
        dist = np.empty((len(Q), self.k), dtype=float)
        for i, row in enumerate(D):
            order = np.lexsort((base, row))[: self.k]
            idx[i] = order
            dist[i] = row[order]
        return dist, idx

    def _neighbor_weights(self, dist_row: np.ndarray) -> np.ndarray:
        if self.weights == "uniform":
            return np.ones_like(dist_row)
        zero = dist_row == 0.0
        if np.any(zero):
            return zero.astype(float)
        return 1.0 / dist_row


class KNNClassifier(_BaseKNN):
    def fit(self, X, y):
        super().fit(X, y)
        self.classes_ = np.unique(self.y_)
        return self

    def predict_proba(self, Q):
        """Vote share per class, columns ordered as classes_."""
        dist, idx = self.kneighbors(Q)
        out = np.zeros((len(dist), len(self.classes_)))
        pos = {c: j for j, c in enumerate(self.classes_)}
        for i in range(len(dist)):
            w = self._neighbor_weights(dist[i])
            for weight, label in zip(w, self.y_[idx[i]]):
                out[i, pos[label]] += weight
            total = out[i].sum()
            if total > 0:
                out[i] /= total
        return out

    def predict(self, Q):
        dist, idx = self.kneighbors(Q)
        preds = []
        for i in range(len(dist)):
            w = self._neighbor_weights(dist[i])
            scores: dict = {}
            nearest: dict = {}
            for weight, d, label in zip(w, dist[i], self.y_[idx[i]]):
                if weight == 0.0:
                    continue
                scores[label] = scores.get(label, 0.0) + weight
                if label not in nearest or d < nearest[label]:
                    nearest[label] = d
            # Highest score, then closest nearest-neighbor, then
            # smallest label -- see module docstring.
            best = min(scores, key=lambda c: (-scores[c], nearest[c], str(c)))
            preds.append(best)
        return np.asarray(preds)


class KNNRegressor(_BaseKNN):
    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        return super().fit(X, y)

    def predict(self, Q):
        dist, idx = self.kneighbors(Q)
        out = np.empty(len(dist), dtype=float)
        for i in range(len(dist)):
            w = self._neighbor_weights(dist[i])
            out[i] = float(np.sum(w * self.y_[idx[i]]) / np.sum(w))
        return out
