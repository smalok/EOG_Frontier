"""Offline training, dataset adaptation, CV splitting, and evaluation metrics.

This package is strictly excluded from production runtime images and must never
be imported by ``backend/app/ml/``.
"""

from .cv_split import FoldSplit, stratified_subject_kfold
from .dataset_adapters import DATASET_REGISTRY, DatasetSpec, resample_to_target_sps
from .metrics import BinaryMetrics, YoudenResult, compute_binary_metrics, optimize_youden_j

__all__ = [
    "DATASET_REGISTRY",
    "BinaryMetrics",
    "DatasetSpec",
    "FoldSplit",
    "YoudenResult",
    "compute_binary_metrics",
    "optimize_youden_j",
    "resample_to_target_sps",
    "stratified_subject_kfold",
]
