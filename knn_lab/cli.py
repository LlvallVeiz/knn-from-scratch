"""Command-line demo: python -m knn_lab [classify|regress|boundary|all]"""
from __future__ import annotations

import argparse
import csv
import sys

import numpy as np

from .data import make_blobs, make_sine, train_test_split
from .metrics import (accuracy, confusion_matrix, mean_absolute_error,
                      precision_recall_f1, r2_score,
                      root_mean_squared_error)
from .model import KNNClassifier, KNNRegressor
from .scaler import StandardScaler
from .selection import decision_boundary_grid, select_k


def demo_classify() -> None:
    X, y = make_blobs(n_per_class=100, seed=42)
    Xtr, Xte, ytr, yte = train_test_split(X, y, seed=123)
    print("=== KNN classification: two overlapping blobs (seed 42) ===")
    print(f"train={len(Xtr)} test={len(Xte)}  feature2 scaled x8 in raw data")

    raw = KNNClassifier(k=5).fit(Xtr, ytr)
    print(f"k=5 raw features        test accuracy = {accuracy(yte, raw.predict(Xte)):.4f}")

    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)
    print(f"scaler mean={np.round(scaler.mean_, 4)} scale={np.round(scaler.scale_, 4)}")
    scaled = KNNClassifier(k=5).fit(Xtr_s, ytr)
    print(f"k=5 standardized        test accuracy = {accuracy(yte, scaled.predict(Xte_s)):.4f}")

    best_k, results = select_k(Xtr, ytr, n_folds=5, seed=0)
    print("5-fold CV on train (standardized inside each fold):")
    for k, score in results.items():
        marker = "  <- best" if k == best_k else ""
        print(f"  k={k:<3} cv accuracy = {score:.4f}{marker}")

    final = KNNClassifier(k=best_k).fit(Xtr_s, ytr)
    pred = final.predict(Xte_s)
    print(f"final k={best_k} standardized  test accuracy = {accuracy(yte, pred):.4f}")
    print(f"confusion matrix (rows=true, cols=pred):\n{confusion_matrix(yte, pred)}")
    prec, rec, f1 = precision_recall_f1(yte, pred, positive=1)
    print(f"class 1: precision={prec:.4f} recall={rec:.4f} f1={f1:.4f}")

    weighted = KNNClassifier(k=best_k, weights="distance").fit(Xtr_s, ytr)
    print(f"final k={best_k} distance-weighted test accuracy = "
          f"{accuracy(yte, weighted.predict(Xte_s)):.4f}")
    for metric in ("manhattan", "cosine"):
        m = KNNClassifier(k=best_k, metric=metric).fit(Xtr_s, ytr)
        print(f"final k={best_k} metric={metric:<10} test accuracy = "
              f"{accuracy(yte, m.predict(Xte_s)):.4f}")


def demo_regress() -> None:
    X, y = make_sine(n=120, seed=7)
    Xtr, Xte, ytr, yte = train_test_split(X, y, seed=99)
    print("\n=== KNN regression: y = sin(x) + noise (seed 7) ===")
    print(f"train={len(Xtr)} test={len(Xte)}")
    for k in (1, 3, 5, 9, 15):
        model = KNNRegressor(k=k).fit(Xtr, ytr)
        pred = model.predict(Xte)
        print(f"  k={k:<3} MAE={mean_absolute_error(yte, pred):.4f} "
              f"RMSE={root_mean_squared_error(yte, pred):.4f} "
              f"R2={r2_score(yte, pred):.4f}")


def demo_boundary(path: str = "examples/decision_boundary.csv") -> None:
    X, y = make_blobs(n_per_class=100, seed=42)
    Xtr, _, ytr, _ = train_test_split(X, y, seed=123)
    scaler = StandardScaler().fit(Xtr)
    best_k, _ = select_k(Xtr, ytr, n_folds=5, seed=0)
    model = KNNClassifier(k=best_k).fit(scaler.transform(Xtr), ytr)
    xs, ys, Z = decision_boundary_grid(model, (-3.0, 3.0), (-3.0, 3.0), resolution=41)
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["x1_standardized", "x2_standardized", "predicted_label"])
        for i, yv in enumerate(ys):
            for j, xv in enumerate(xs):
                writer.writerow([f"{xv:.4f}", f"{yv:.4f}", int(Z[i, j])])
    frac1 = float(np.mean(Z == 1))
    print(f"\n=== Decision boundary grid (k={best_k}, standardized space) ===")
    print(f"wrote {path}: 41x41 grid over [-3,3]^2, "
          f"fraction predicted class 1 = {frac1:.4f}")
    # ASCII map, top row = largest x2. '#' = class 1, '.' = class 0.
    step = 2
    for i in range(len(ys) - 1, -1, -step):
        print("".join("#" if Z[i, j] == 1 else "." for j in range(0, len(xs), step)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="knn_lab", description=__doc__)
    parser.add_argument("mode", nargs="?", default="all",
                        choices=("classify", "regress", "boundary", "all"))
    parser.add_argument("--boundary-csv", default="examples/decision_boundary.csv")
    args = parser.parse_args(argv)
    if args.mode in ("classify", "all"):
        demo_classify()
    if args.mode in ("regress", "all"):
        demo_regress()
    if args.mode in ("boundary", "all"):
        demo_boundary(args.boundary_csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
