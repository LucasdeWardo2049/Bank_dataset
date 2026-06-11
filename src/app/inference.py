"""Prediction service for the bank marketing API."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DEFAULT_CONVERSION_THRESHOLD, PRIMARY_METRIC, PROJECT_NAME
from .features import prepare_features
from .model_artifact import load_bank_model_artifact, load_model_metadata, resolve_threshold
from .torch_dnn import BankDNN, build_torch_dnn, predict_torch_dnn_positive_probability
from .types import BankModelArtifact, CustomerPayload, HealthResult, ModelMetadata, PredictionResult


class PredictionService:
    """Keep the model artifact loaded once and serve predictions."""

    def __init__(self, bank_model_artifact: BankModelArtifact, artifact_path: Path, metadata: ModelMetadata) -> None:
        self.artifact = bank_model_artifact
        self.artifact_path = artifact_path
        self.metadata = metadata
        self.threshold = resolve_threshold(bank_model_artifact, metadata)
        self.selected_recommendation = bank_model_artifact.get("selected_recommendation", {})
        self.artifact_type = str(bank_model_artifact.get("artifact_type", "single_model"))
        self.model_name = str(self.selected_recommendation.get("Modelo") or metadata.get("model_name") or "unknown")
        self.torch_dnn_model: BankDNN | None = None
        self.torch_dnn_scaler = None
        if self.artifact_type == "torch_dnn":
            self.torch_dnn_model = build_torch_dnn(bank_model_artifact)
            self.torch_dnn_scaler = bank_model_artifact.get("scaler")

    @classmethod
    def load(cls, artifact_path: str | Path | None = None) -> "PredictionService":
        loaded_artifact = load_bank_model_artifact(artifact_path)
        return cls(
            bank_model_artifact=loaded_artifact["artifact"],
            artifact_path=loaded_artifact["artifact_path"],
            metadata=load_model_metadata(),
        )

    def predict(self, raw_customer_payload: CustomerPayload) -> PredictionResult:
        aligned_feature_frame = prepare_features(raw_customer_payload, self.artifact)
        positive_probability = float(self._predict_positive_probability(aligned_feature_frame)[0])
        predicted_class = int(positive_probability >= self.threshold)
        return self._prediction_result(positive_probability, predicted_class)

    def health(self) -> HealthResult:
        return {
            "status": "ok",
            "project_name": PROJECT_NAME,
            "model_name": self.model_name,
            "artifact_type": self.artifact_type,
            "artifact_path": str(self.artifact_path),
            "feature_count": len(self.artifact.get("feature_columns", [])),
            "threshold": self.threshold,
            "primary_metric": PRIMARY_METRIC,
            "duration_removed": not bool(self.artifact.get("include_duration", False)),
            "message": "Modelo operacional carregado de models/best_model.joblib, com o preprocessamento do notebook atual.",
        }

    def _predict_positive_probability(self, aligned_feature_frame: pd.DataFrame) -> np.ndarray:
        if self.artifact_type == "torch_dnn":
            if self.torch_dnn_model is None:
                raise ValueError("Invalid torch_dnn artifact: model was not initialized.")
            return predict_torch_dnn_positive_probability(
                self.torch_dnn_model,
                self.torch_dnn_scaler,
                aligned_feature_frame,
            )

        model = self._single_model()
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(aligned_feature_frame)
            return np.asarray(probabilities)[:, 1]
        if hasattr(model, "decision_function"):
            scores = np.asarray(model.decision_function(aligned_feature_frame))
            if scores.ndim > 1:
                scores = scores[:, 1]
            return 1.0 / (1.0 + np.exp(-scores))
        predictions = np.asarray(model.predict(aligned_feature_frame), dtype=float)
        return np.clip(predictions, 0.0, 1.0)

    def _single_model(self) -> object:
        model = self.artifact.get("model")
        if model is None:
            raise ValueError("Invalid single_model artifact: model is None. Expected sklearn-like model.")
        if not hasattr(model, "predict"):
            raise TypeError(f"Invalid model type {type(model).__name__}: expected predict method.")
        return model

    def _prediction_result(self, positive_probability: float, predicted_class: int) -> PredictionResult:
        predicted_label = "yes" if predicted_class == 1 else "no"
        return {
            "positive_probability": positive_probability,
            "threshold": self.threshold,
            "predicted_class": predicted_class,
            "predicted_label": predicted_label,
            "explanation": self._prediction_explanation(positive_probability, predicted_label),
            "model_name": self.model_name,
            "artifact_type": self.artifact_type,
            "duration_removed": not bool(self.artifact.get("include_duration", False)),
        }

    def _prediction_explanation(self, positive_probability: float, predicted_label: str) -> str:
        relation = "acima ou igual" if positive_probability >= self.threshold else "abaixo"
        return (
            f"A probabilidade estimada foi {positive_probability:.3f}, {relation} do threshold "
            f"operacional {self.threshold:.3f}; por isso a classe prevista e '{predicted_label}'."
        )


@lru_cache(maxsize=1)
def get_prediction_service() -> PredictionService:
    """Load the model artifact once per process."""
    return PredictionService.load()


def reload_prediction_service() -> PredictionService:
    """Clear the in-process cache and reload the current joblib artifact."""
    get_prediction_service.cache_clear()
    return get_prediction_service()
