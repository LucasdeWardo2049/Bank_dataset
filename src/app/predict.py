"""Compatibility exports for the serving layer.

New code should import from config, features, or inference directly.
"""

from __future__ import annotations

from .config import DEFAULT_CUSTOMER_VALUES as DEFAULT_INPUT_VALUES
from .features import add_non_leaking_features, prepare_features, prepare_reference_notebook_features
from .inference import PredictionService, get_prediction_service

__all__ = [
    "DEFAULT_INPUT_VALUES",
    "PredictionService",
    "add_non_leaking_features",
    "get_prediction_service",
    "prepare_features",
    "prepare_reference_notebook_features",
]
