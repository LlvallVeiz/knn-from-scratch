import numpy as np
import pytest

from knn_lab.data import make_blobs, train_test_split
from knn_lab.metrics import (accuracy, confusion_matrix,
                             precision_recall_f1, r2_score)
from knn_lab.model import KNNClassifier
from knn_lab.scaler import StandardScaler
from knn_lab.selection import (cross_val_accuracy, decision_boundary_grid,
                               select_k, stratified_folds)


def test_confusion_and_prf_hand_checked():
    y_true = [0, 0, 1, 1, 1]
    y_pred = [0, 1, 1, 1, 0]
    # tp=2 (idx2,3), fp=1 (idx1), fn=1 (idx4), tn=1 (idx0)
    assert confusion_matrix(y_true, y_pred).tolist() == [[1, 1], [1, 2]]
    assert accuracy(y_true, y_pred) == pytest.approx(3 / 5)
    prec, rec, f1 = precision_recall_f1(y_true, y_pred, positive=1)
    assert (prec, rec, f1) == pytest.approx((2 / 3, 2 / 3, 2 / 3))


def test_r2_hand_checked():
    assert r2_score([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    # Predicting the mean gives R^2 = 0 by definition.
    assert r2_score([1, 2, 3], [2, 2, 2]) == pytest.approx(0.0)


def test_stratified_folds_cover_all_indices_once():
    y = np.array([0] * 10 + [1] * 10)
    folds = stratified_folds(y, n_folds=5, seed=0)
    assert sorted(np.concatenate(folds).tolist()) == list(range(20))
    for fold in folds:
        assert len(fold) == 4
        assert np.sum(y[fold] == 0) == 2  # proportions preserved


def test_cross_val_and_select_k_on_blobs():
    X, y = make_blobs(n_per_class=50, seed=42)
    score_k5 = cross_val_accuracy(X, y, k=5, n_folds=5, seed=0)
    assert 0.5 < score_k5 <= 1.0
    best_k, results = select_k(X, y, ks=(1, 3, 5, 9), n_folds=5, seed=0)
    assert best_k in (1, 3, 5, 9)
    assert results[best_k] == max(results.values())
    # Deterministic: same seed, same numbers.
    assert cross_val_accuracy(X, y, k=5, n_folds=5, seed=0) == score_k5


def test_standardization_helps_on_scaled_feature_demo_data():
    # Feature 2 is scaled x8 and carries no extra signal; raw
    # distances are dominated by it. On this seeded split the
    # standardized k=5 model must not do worse than the raw one.
    X, y = make_blobs(n_per_class=100, seed=42)
    Xtr, Xte, ytr, yte = train_test_split(X, y, seed=123)
    raw_acc = accuracy(yte, KNNClassifier(k=5).fit(Xtr, ytr).predict(Xte))
    scaler = StandardScaler().fit(Xtr)
    scaled_acc = accuracy(
        yte,
        KNNClassifier(k=5).fit(scaler.transform(Xtr), ytr)
        .predict(scaler.transform(Xte)),
    )
    assert scaled_acc >= raw_acc


def test_decision_boundary_grid_shape_and_labels():
    X = np.array([[0.0, 0.0], [0.0, 1.0], [3.0, 0.0], [3.0, 1.0]])
    y = np.array([0, 0, 1, 1])
    model = KNNClassifier(k=1).fit(X, y)
    xs, ys, Z = decision_boundary_grid(model, (0.0, 3.0), (0.0, 1.0), resolution=7)
    assert Z.shape == (7, 7)
    assert set(np.unique(Z).tolist()) <= {0, 1}
    # Left edge is class 0 territory, right edge class 1.
    assert np.all(Z[:, 0] == 0)
    assert np.all(Z[:, -1] == 1)
