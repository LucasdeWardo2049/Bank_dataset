"""Shared typed contracts for the serving layer."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, TypedDict

import numpy as np
import pandas as pd


CustomerPayload = Mapping[str, object]
CustomerPayloadBatch = CustomerPayload | Sequence[CustomerPayload]


class PredictProbaModel(Protocol):
    """Protocol for sklearn-like classifiers used by the API."""

    def predict(self, aligned_feature_frame: pd.DataFrame) -> np.ndarray:
        """Return class predictions for an aligned feature frame."""

    def predict_proba(self, aligned_feature_frame: pd.DataFrame) -> np.ndarray:
        """Return class probabilities for an aligned feature frame."""


class BankModelArtifact(TypedDict, total=False):
    """Joblib artifact exported by the notebook presentation cell."""

    architecture: Mapping[str, int]
    artifact_type: str
    binary_columns: list[str]
    categorical_columns: list[str]
    feature_columns: list[str]
    feature_engineering: list[str]
    include_duration: bool
    model: PredictProbaModel
    models: Mapping[str, PredictProbaModel]
    protocol: str
    scaler: Any
    selected_recommendation: Mapping[str, object]
    state_dict: Mapping[str, object]
    target_column: str
    threshold: float
    threshold_results: list[Mapping[str, object]]
    training_losses: list[float]


class ModelMetadata(TypedDict, total=False):
    """Deploy metadata stored in models/model_metadata.json."""

    artifact_type: str
    feature_engineering: list[str]
    include_duration: bool
    model_name: str
    primary_metric: str
    problem_type: str
    project_name: str
    protocol: str
    selected_recommendation: Mapping[str, object]
    target: str
    threshold: float


class PredictionResult(TypedDict):
    """Stable JSON response returned by the prediction service."""

    positive_probability: float
    threshold: float
    predicted_class: int
    predicted_label: str
    explanation: str
    model_name: str
    artifact_type: str
    duration_removed: bool


class HealthResult(TypedDict):
    """Stable JSON response returned by health endpoints."""

    status: str
    project_name: str
    model_name: str
    artifact_type: str
    artifact_path: str
    feature_count: int
    threshold: float
    primary_metric: str
    duration_removed: bool
    message: str


class LoadedArtifact(TypedDict):
    """Artifact plus resolved source path."""

    artifact: BankModelArtifact
    artifact_path: Path
