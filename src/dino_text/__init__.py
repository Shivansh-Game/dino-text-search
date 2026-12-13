"""Drop-in text search for existing DINOv2/DINOv3 vector databases."""

from .eval import evaluate_retrieval, mutual_knn
from .procrustes import ProcrustesRotation, fit_rotation
from .query import DinoTextQuery
from .train import fit_adapter, fit_ridge

__all__ = [
    "DinoTextQuery",
    "ProcrustesRotation",
    "fit_adapter",
    "fit_ridge",
    "fit_rotation",
    "evaluate_retrieval",
    "mutual_knn",
]