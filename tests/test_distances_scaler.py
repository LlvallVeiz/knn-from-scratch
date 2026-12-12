import math

import numpy as np
import pytest

from knn_lab.distances import (cosine_distance, euclidean, manhattan,
                               minkowski, pairwise_distances)
from knn_lab.scaler import StandardScaler


def test_euclidean_hand_checked():
    # 3-4-5 triangle.
    assert euclidean([0, 0], [3, 4]) == pytest.approx(5.0)
    assert euclidean([1, -2, 3], [1, -2, 3]) == 0.0


def test_manhattan_hand_checked():
    assert manhattan([0, 0], [3, -4]) == pytest.approx(7.0)
    assert manhattan([1, 2], [-1, -2]) == pytest.approx(6.0)


def test_minkowski_special_cases():
    a, b = [0.0, 0.0], [3.0, 4.0]
    assert minkowski(a, b, p=1) == pytest.approx(manhattan(a, b))
    assert minkowski(a, b, p=2) == pytest.approx(euclidean(a, b))
    # p=3: (27 + 64)^(1/3) = 91^(1/3)
    assert minkowski(a, b, p=3) == pytest.approx(91 ** (1 / 3))
    with pytest.raises(ValueError):
        minkowski(a, b, p=0)


def test_cosine_hand_checked():
    assert cosine_distance([1, 0], [1, 0]) == pytest.approx(0.0)
    assert cosine_distance([1, 0], [0, 1]) == pytest.approx(1.0)
    assert cosine_distance([1, 0], [-1, 0]) == pytest.approx(2.0)
    # [1,1] vs [1,0]: sim = 1/sqrt(2)
    assert cosine_distance([1, 1], [1, 0]) == pytest.approx(1 - 1 / math.sqrt(2))
    # Scale invariance: direction only.
    assert cosine_distance([2, 2], [5, 0]) == pytest.approx(
        cosine_distance([1, 1], [1, 0]))
    with pytest.raises(ValueError):
        cosine_distance([0, 0], [1, 0])


def test_pairwise_matches_scalar_functions():
    # No zero vectors: cosine distance is undefined for them (tested above).
    X = np.array([[1.0, 0.0], [3.0, 4.0], [1.0, 1.0]])
    Q = np.array([[2.0, 0.0], [2.0, 2.0]])
    for metric, fn in [("euclidean", euclidean), ("manhattan", manhattan),
                       ("cosine", cosine_distance)]:
        D = pairwise_distances(X, Q, metric=metric)
        assert D.shape == (2, 3)
        for i in range(2):
            for j in range(3):
                assert D[i, j] == pytest.approx(fn(Q[i], X[j]))
    D = pairwise_distances(X, Q, metric="minkowski", p=3)
    assert D[0, 1] == pytest.approx(minkowski(Q[0], X[1], p=3))
    with pytest.raises(ValueError):
        pairwise_distances(X, Q, metric="chebyshev")


def test_scaler_hand_checked():
    # Column 0: values 1,3 -> mean 2, population std 1.
    # Column 1: constant 10 -> scale falls back to 1, maps to 0.
    X = np.array([[1.0, 10.0], [3.0, 10.0]])
    scaler = StandardScaler().fit(X)
    assert scaler.mean_ == pytest.approx([2.0, 10.0])
    assert scaler.scale_ == pytest.approx([1.0, 1.0])
    assert scaler.transform(X) == pytest.approx(np.array([[-1.0, 0.0], [1.0, 0.0]]))


def test_scaler_standardizes_to_zero_mean_unit_std():
    rng = np.random.default_rng(0)
    X = rng.normal(loc=[100.0, -5.0], scale=[50.0, 0.5], size=(200, 2))
    Z = StandardScaler().fit_transform(X)
    assert np.mean(Z, axis=0) == pytest.approx([0.0, 0.0], abs=1e-12)
    assert np.std(Z, axis=0) == pytest.approx([1.0, 1.0])
