import numpy as np
import pytest

from knn_lab.metrics import accuracy
from knn_lab.model import KNNClassifier, KNNRegressor

# Hand-checkable training set:
#   idx0 (0,0) label 0    idx1 (0,2) label 0
#   idx2 (3,0) label 1    idx3 (3,2) label 1
X_SMALL = np.array([[0.0, 0.0], [0.0, 2.0], [3.0, 0.0], [3.0, 2.0]])
Y_SMALL = np.array([0, 0, 1, 1])


def test_nearest_neighbors_hand_checked():
    model = KNNClassifier(k=3).fit(X_SMALL, Y_SMALL)
    dist, idx = model.kneighbors([[0.4, 0.0]])
    # Distances: to idx0 = 0.4, idx1 = sqrt(0.16+4), idx2 = 2.6, idx3 larger.
    assert idx[0].tolist() == [0, 1, 2]
    assert dist[0] == pytest.approx([0.4, np.sqrt(4.16), 2.6])
    assert model.predict([[0.4, 0.0]]).tolist() == [0]
    assert model.predict([[2.6, 2.0]]).tolist() == [1]


def test_k1_training_accuracy_is_one():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 3))
    y = rng.integers(0, 3, size=60)
    model = KNNClassifier(k=1).fit(X, y)
    # Each training point is its own nearest neighbor at distance 0.
    assert accuracy(y, model.predict(X)) == 1.0


def test_tie_breaking_is_deterministic():
    # Query (1,0) is equidistant (1.0) from idx0 label 0 and idx1 label 1.
    X = np.array([[0.0, 0.0], [2.0, 0.0]])
    y = np.array([0, 1])
    model = KNNClassifier(k=2).fit(X, y)
    dist, idx = model.kneighbors([[1.0, 0.0]])
    assert idx[0].tolist() == [0, 1]  # equal distance -> lower index first
    # Vote tie 1-1, nearest distances equal -> smallest label wins.
    assert model.predict([[1.0, 0.0]]).tolist() == [0]
    # Reversing the training order flips the neighbor order but the
    # documented vote rule still picks the smallest label.
    flipped = KNNClassifier(k=2).fit(X[::-1], y[::-1])
    assert flipped.predict([[1.0, 0.0]]).tolist() == [0]


def test_distance_weighting_can_flip_uniform_vote():
    # One very close label-1 point vs two farther label-0 points.
    X = np.array([[0.1, 0.0], [2.0, 0.0], [2.1, 0.0]])
    y = np.array([1, 0, 0])
    uniform = KNNClassifier(k=3, weights="uniform").fit(X, y)
    weighted = KNNClassifier(k=3, weights="distance").fit(X, y)
    assert uniform.predict([[0.0, 0.0]]).tolist() == [0]   # 2 votes vs 1
    # weights: 10 vs 0.5 + ~0.476 -> label 1 wins.
    assert weighted.predict([[0.0, 0.0]]).tolist() == [1]


def test_zero_distance_neighbor_dominates_distance_weights():
    X = np.array([[0.0, 0.0], [0.5, 0.0], [0.6, 0.0]])
    y = np.array([1, 0, 0])
    model = KNNClassifier(k=3, weights="distance").fit(X, y)
    assert model.predict([[0.0, 0.0]]).tolist() == [1]
    assert model.predict_proba([[0.0, 0.0]]) == pytest.approx(np.array([[0.0, 1.0]]))


def test_predict_proba_sums_to_one():
    model = KNNClassifier(k=3).fit(X_SMALL, Y_SMALL)
    proba = model.predict_proba([[0.4, 0.0], [2.6, 2.0]])
    assert proba.sum(axis=1) == pytest.approx([1.0, 1.0])
    # Neighbors of (0.4,0) have labels 0,0,1 -> shares 2/3, 1/3.
    assert proba[0] == pytest.approx([2 / 3, 1 / 3])


def test_regressor_hand_checked():
    X = np.array([[0.0], [1.0], [2.0], [10.0]])
    y = np.array([0.0, 10.0, 20.0, 100.0])
    uniform = KNNRegressor(k=2).fit(X, y)
    # Query 1.4: neighbors x=1 (d=0.4) and x=2 (d=0.6) -> mean 15.
    assert uniform.predict([[1.4]]) == pytest.approx([15.0])
    weighted = KNNRegressor(k=2, weights="distance").fit(X, y)
    expected = (10.0 / 0.4 + 20.0 / 0.6) / (1 / 0.4 + 1 / 0.6)
    assert weighted.predict([[1.4]]) == pytest.approx([expected])
    # k=1 interpolates the nearest value exactly.
    assert KNNRegressor(k=1).fit(X, y).predict([[9.0]]) == pytest.approx([100.0])


def test_validation_errors():
    with pytest.raises(ValueError):
        KNNClassifier(k=0)
    with pytest.raises(ValueError):
        KNNClassifier(k=5).fit(X_SMALL, Y_SMALL)  # k > n_train
    with pytest.raises(ValueError):
        KNNClassifier(metric="chebyshev")
    model = KNNClassifier(k=1).fit(X_SMALL, Y_SMALL)
    with pytest.raises(ValueError):
        model.predict([[1.0, 2.0, 3.0]])
