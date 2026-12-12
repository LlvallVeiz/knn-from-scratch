"""Distance functions, written from their definitions.

NumPy is used only as an array container / arithmetic engine; every
formula below is spelled out here rather than delegated to a library.
"""
from __future__ import annotations

import numpy as np


def _pair(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"vectors must be 1-D with equal shape, got {a.shape} and {b.shape}")
    return a, b


def euclidean(a, b) -> float:
    """sqrt(sum((a_i - b_i)^2)) -- the L2 norm of the difference."""
    a, b = _pair(a, b)
    diff = a - b
    return float(np.sqrt(np.sum(diff * diff)))


def manhattan(a, b) -> float:
    """sum(|a_i - b_i|) -- the L1 norm of the difference."""
    a, b = _pair(a, b)
    return float(np.sum(np.abs(a - b)))


def minkowski(a, b, p: float = 2.0) -> float:
    """(sum(|a_i - b_i|^p))^(1/p). p=1 is Manhattan, p=2 is Euclidean."""
    if p <= 0:
        raise ValueError("p must be positive")
    a, b = _pair(a, b)
    return float(np.sum(np.abs(a - b) ** p) ** (1.0 / p))


def cosine_distance(a, b) -> float:
    """1 - (a.b) / (||a|| ||b||). 0 = same direction, 2 = opposite.

    Undefined for the zero vector (it has no direction), so that case
    raises instead of silently returning a number.
    """
    a, b = _pair(a, b)
    na = float(np.sqrt(np.sum(a * a)))
    nb = float(np.sqrt(np.sum(b * b)))
    if na == 0.0 or nb == 0.0:
        raise ValueError("cosine distance is undefined for the zero vector")
    sim = float(np.sum(a * b)) / (na * nb)
    # Clamp rounding noise so identical vectors give exactly 0.
    sim = max(-1.0, min(1.0, sim))
    return 1.0 - sim


METRICS = ("euclidean", "manhattan", "minkowski", "cosine")


def pairwise_distances(X, Q, metric: str = "euclidean", p: float = 2.0) -> np.ndarray:
    """Distance matrix of shape (len(Q), len(X)): rows are queries.

    Brute force on purpose -- this is the definition of the algorithm,
    and the lab data is small. No KD-tree / ball-tree acceleration.
    """
    X = np.asarray(X, dtype=float)
    Q = np.asarray(Q, dtype=float)
    if X.ndim != 2 or Q.ndim != 2 or X.shape[1] != Q.shape[1]:
        raise ValueError(f"X {X.shape} and Q {Q.shape} must be 2-D with equal width")
    if metric == "euclidean":
        diff = Q[:, None, :] - X[None, :, :]
        return np.sqrt(np.sum(diff * diff, axis=2))
    if metric == "manhattan":
        return np.sum(np.abs(Q[:, None, :] - X[None, :, :]), axis=2)
    if metric == "minkowski":
        if p <= 0:
            raise ValueError("p must be positive")
        return np.sum(np.abs(Q[:, None, :] - X[None, :, :]) ** p, axis=2) ** (1.0 / p)
    if metric == "cosine":
        xn = np.sqrt(np.sum(X * X, axis=1))
        qn = np.sqrt(np.sum(Q * Q, axis=1))
        if np.any(xn == 0.0) or np.any(qn == 0.0):
            raise ValueError("cosine distance is undefined for the zero vector")
        sim = (Q @ X.T) / np.outer(qn, xn)
        return 1.0 - np.clip(sim, -1.0, 1.0)
    raise ValueError(f"unknown metric {metric!r}; expected one of {METRICS}")
