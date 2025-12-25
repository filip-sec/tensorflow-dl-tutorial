"""Model architectures for regression and classification"""

from .regression import build_regression_model
from .classification import build_binary_classifier, build_multiclass_classifier

__all__ = [
    "build_regression_model",
    "build_binary_classifier",
    "build_multiclass_classifier",
]

