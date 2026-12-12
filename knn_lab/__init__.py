"""K-nearest neighbors from first principles (NumPy arrays only)."""
from .distances import cosine_distance, euclidean, manhattan, minkowski
from .model import KNNClassifier, KNNRegressor
from .scaler import StandardScaler

__all__ = [
    "KNNClassifier",
    "KNNRegressor",
    "StandardScaler",
    "euclidean",
    "manhattan",
    "minkowski",
    "cosine_distance",
]
