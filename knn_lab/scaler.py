"""Feature standardization (z-scores), fitted on training data only."""
from __future__ import annotations

import numpy as np


class StandardScaler:
    """x' = (x - mean) / std, per feature.

    Uses the population standard deviation (ddof=0), matching the
    convention of common ML toolkits. A constant feature has std 0;
    its scale is set to 1 so it maps to all-zeros instead of NaN --
    it carries no distance information either way.

    Why it matters for KNN: distances add up squared feature
    differences, so a feature measured in thousands dominates one
    measured in fractions unless both are put on a common scale.
    """

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or len(X) == 0:
            raise ValueError("X must be a non-empty 2-D array")
        self.mean_ = np.mean(X, axis=0)
        std = np.std(X, axis=0)  # population std, ddof=0
        self.scale_ = np.where(std == 0.0, 1.0, std)
        self.n_features_ = X.shape[1]
        return self

    def transform(self, X):
        if not hasattr(self, "mean_"):
            raise RuntimeError("StandardScaler is not fitted yet")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError(f"expected (*, {self.n_features_}), got {X.shape}")
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)
