"""Choosing k by cross-validation, and decision-boundary grids."""
from __future__ import annotations

import numpy as np

from .metrics import accuracy
from .model import KNNClassifier
from .scaler import StandardScaler


def stratified_folds(y, n_folds: int = 5, seed: int = 0):
    """Fold index arrays that keep class proportions roughly equal.

    Each class's indices are shuffled (seeded) and dealt round-robin
    into folds, so every fold sees every class.
    """
    y = np.asarray(y)
    if n_folds < 2 or n_folds > len(y):
        raise ValueError("n_folds must be in [2, n_samples]")
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        for j, i in enumerate(idx):
            folds[j % n_folds].append(int(i))
    return [np.array(sorted(f), dtype=int) for f in folds]


def cross_val_accuracy(X, y, k: int, n_folds: int = 5, seed: int = 0,
                       weights: str = "uniform", metric: str = "euclidean",
                       p: float = 2.0, scale: bool = True) -> float:
    """Mean held-out accuracy over stratified folds.

    The scaler is refit inside each fold on the training part only --
    fitting it on all data first would leak fold statistics.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    folds = stratified_folds(y, n_folds=n_folds, seed=seed)
    scores = []
    all_idx = np.arange(len(X))
    for test_idx in folds:
        train_idx = np.setdiff1d(all_idx, test_idx)
        Xtr, Xte = X[train_idx], X[test_idx]
        if scale:
            scaler = StandardScaler().fit(Xtr)
            Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)
        model = KNNClassifier(k=k, weights=weights, metric=metric, p=p)
        model.fit(Xtr, y[train_idx])
        scores.append(accuracy(y[test_idx], model.predict(Xte)))
    return float(np.mean(scores))


def select_k(X, y, ks=(1, 3, 5, 7, 9, 11, 15, 21), **cv_kwargs):
    """Return (best_k, {k: cv_accuracy}). Ties go to the larger k
    (smoother boundary, lower variance) -- a deliberate, stated rule."""
    results = {k: cross_val_accuracy(X, y, k=k, **cv_kwargs) for k in ks}
    best_k = max(results, key=lambda k: (results[k], k))
    return best_k, results


def decision_boundary_grid(model: KNNClassifier, x_range, y_range,
                           resolution: int = 41):
    """Predict on a regular 2-D grid; returns (xs, ys, Z) where
    Z[i, j] is the predicted label at (xs[j], ys[i])."""
    if model.n_features_ != 2:
        raise ValueError("decision boundary grid needs a 2-D model")
    xs = np.linspace(x_range[0], x_range[1], resolution)
    ys = np.linspace(y_range[0], y_range[1], resolution)
    grid = np.array([(x, y) for y in ys for x in xs], dtype=float)
    Z = model.predict(grid).reshape(resolution, resolution)
    return xs, ys, Z
