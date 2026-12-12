"""Seeded synthetic datasets and a deterministic train/test split."""
from __future__ import annotations

import numpy as np


def make_blobs(n_per_class: int = 100, seed: int = 42, spread: float = 1.0):
    """Two overlapping 2-D Gaussian blobs, centers (-1.2, 0) and (1.2, 0).

    The classes overlap on purpose: with well-separated blobs every k
    scores 100% and cross-validation has nothing to choose between.
    Feature 2 is scaled x8 after generation so the demo can show why
    standardization matters (raw distances are dominated by feature 2,
    which carries no class signal beyond the same spread).
    """
    rng = np.random.default_rng(seed)
    a = rng.normal(loc=(-1.2, 0.0), scale=spread, size=(n_per_class, 2))
    b = rng.normal(loc=(1.2, 0.0), scale=spread, size=(n_per_class, 2))
    X = np.vstack([a, b])
    X[:, 1] *= 8.0
    y = np.array([0] * n_per_class + [1] * n_per_class)
    order = rng.permutation(len(X))
    return X[order], y[order]


def make_sine(n: int = 120, seed: int = 7, noise: float = 0.15):
    """y = sin(x) + noise on x in [0, 2*pi], for the regressor demo."""
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0.0, 2.0 * np.pi, size=n))
    y = np.sin(x) + rng.normal(0.0, noise, size=n)
    return x.reshape(-1, 1), y


def train_test_split(X, y, test_fraction: float = 0.25, seed: int = 123):
    """Shuffled split with a fixed seed; returns Xtr, Xte, ytr, yte."""
    X = np.asarray(X)
    y = np.asarray(y)
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1)")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X))
    n_test = int(round(len(X) * test_fraction))
    test_idx, train_idx = order[:n_test], order[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
