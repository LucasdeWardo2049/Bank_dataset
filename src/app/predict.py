"""Model loading, feature alignment, and inference helpers."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import load


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_ARTIFACT_PATH = PROJECT_ROOT / "outputs" / "model_artifacts" / "presentation_final_model.joblib"
MODEL_ARTIFACT_PATH = MODELS_DIR / "best_model.joblib"
THRESHOLD_PATH = MODELS_DIR / "threshold.json"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

DEFAULT_INPUT_VALUES: dict[str, Any] = {
    "age": 40,
    "job": "unknown",
    "marital": "married",
    "education": "secondary",
    "default": "no",
    "balance": 0.0,
    "housing": "no",
    "loan": "no",
    "contact": "unknown",
    "day": 5,
    "month": "may",
    "campaign": 1,
    "pdays": -1,
    "previous": 0,
    "poutcome": "unknown",
}
NUMERIC_COLUMNS = ["age", "balance", "day", "campaign", "pdays", "previous"]
TEXT_COLUMNS = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]


def _resolve_artifact_path() -> Path:
    env_path = os.getenv("MODEL_ARTIFACT_PATH")
    candidates = [
        Path(env_path) if env_path else None,
        MODEL_ARTIFACT_PATH,
        OUTPUT_ARTIFACT_PATH,
    ]
    for candidate in candidates:
        if candidate and candidate.exists():
            return candidate
    searched = ", ".join(str(path) for path in candidates if path)
    raise FileNotFoundError(f"Model artifact not found. Searched: {searched}")


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _normalize_columns_and_text(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    normalized.columns = normalized.columns.astype(str).str.strip()
    text_columns = [
        col
        for col in normalized.columns
        if pd.api.types.is_object_dtype(normalized[col]) or pd.api.types.is_string_dtype(normalized[col])
    ]
    for col in text_columns:
        normalized[col] = normalized[col].astype("string").str.strip().str.lower()
    return normalized


def _coerce_yes_no(series: pd.Series) -> pd.Series:
    normalized = series.astype("string").str.strip().str.lower()
    mapping = {
        "yes": 1,
        "y": 1,
        "true": 1,
        "1": 1,
        "no": 0,
        "n": 0,
        "false": 0,
        "0": 0,
    }
    return normalized.map(mapping).fillna(0).astype(int)


def add_non_leaking_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create the same no-leakage features used by the final notebook."""
    featured = df.copy()
    featured["was_previously_contacted"] = (featured["pdays"] != -1).astype(int)
    featured["campaign_log"] = np.log1p(featured["campaign"].clip(lower=0))
    featured["balance_log_signed"] = np.sign(featured["balance"]) * np.log1p(np.abs(featured["balance"]))
    featured["age_group"] = pd.cut(
        featured["age"],
        bins=[17, 29, 39, 49, 59, np.inf],
        labels=["18-29", "30-39", "40-49", "50-59", "60+"],
        include_lowest=True,
    ).astype("string")
    return featured


def prepare_features(records: dict[str, Any] | list[dict[str, Any]], artifact: dict[str, Any]) -> pd.DataFrame:
    """Convert API records to the exact feature matrix expected by the artifact."""
    if isinstance(records, dict):
        records = [records]

    df = _normalize_columns_and_text(pd.DataFrame(records))
    for column, default_value in DEFAULT_INPUT_VALUES.items():
        if column not in df.columns:
            df[column] = default_value

    df = df.drop(columns=[col for col in ["duration", "deposit", "y"] if col in df.columns])

    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(DEFAULT_INPUT_VALUES[column])

    for column in TEXT_COLUMNS:
        df[column] = df[column].fillna(DEFAULT_INPUT_VALUES[column]).astype("string").str.strip().str.lower()

    for column in artifact.get("binary_columns", ["default", "housing", "loan"]):
        if column in df.columns:
            df[column] = _coerce_yes_no(df[column])

    df = add_non_leaking_features(df)

    categorical_columns = [col for col in artifact.get("categorical_columns", []) if col in df.columns]
    encoded = pd.get_dummies(df, columns=categorical_columns, prefix=categorical_columns, drop_first=False)
    bool_columns = encoded.select_dtypes(include=["bool"]).columns
    encoded[bool_columns] = encoded[bool_columns].astype(int)

    feature_columns = artifact.get("feature_columns", [])
    if not feature_columns:
        raise ValueError("Artifact does not contain feature_columns.")

    return encoded.reindex(columns=feature_columns, fill_value=0)


class PredictionService:
    """Thin service object that keeps the model artifact loaded once."""

    def __init__(self, artifact: dict[str, Any], artifact_path: Path) -> None:
        self.artifact = artifact
        self.artifact_path = artifact_path
        self.metadata = _load_json(METADATA_PATH)
        self.threshold_config = _load_json(THRESHOLD_PATH)
        self.threshold = float(
            self.artifact.get("threshold")
            or self.threshold_config.get("threshold")
            or self.metadata.get("threshold")
            or 0.39
        )
        self.selected = self.artifact.get("selected_recommendation", {})
        self.artifact_type = str(self.artifact.get("artifact_type", "single_model"))
        self.model_name = str(self.selected.get("Modelo") or self.metadata.get("model_name") or "unknown")

    @classmethod
    def load(cls, artifact_path: str | Path | None = None) -> "PredictionService":
        resolved_path = Path(artifact_path) if artifact_path else _resolve_artifact_path()
        artifact = load(resolved_path)
        if not isinstance(artifact, dict):
            raise TypeError("Expected a dictionary artifact saved by the presentation export cell.")
        return cls(artifact=artifact, artifact_path=resolved_path)

    def _predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        if self.artifact_type == "soft_voting":
            models = self.artifact.get("models", {})
            if not models:
                raise ValueError("Soft voting artifact does not contain member models.")
            probabilities = [model.predict_proba(features)[:, 1] for model in models.values()]
            return np.mean(probabilities, axis=0)

        model = self.artifact.get("model")
        if model is None:
            raise ValueError("Single model artifact does not contain a model.")
        return model.predict_proba(features)[:, 1]

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        features = prepare_features(payload, self.artifact)
        probability = float(self._predict_proba(features)[0])
        predicted_class = int(probability >= self.threshold)
        predicted_label = "yes" if predicted_class == 1 else "no"
        relation = "acima ou igual" if predicted_class == 1 else "abaixo"
        explanation = (
            f"A probabilidade estimada foi {probability:.3f}, {relation} do threshold "
            f"operacional {self.threshold:.3f}; por isso a classe prevista e '{predicted_label}'."
        )
        return {
            "positive_probability": probability,
            "threshold": self.threshold,
            "predicted_class": predicted_class,
            "predicted_label": predicted_label,
            "explanation": explanation,
            "model_name": self.model_name,
            "artifact_type": self.artifact_type,
            "duration_removed": not bool(self.artifact.get("include_duration", False)),
        }

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "project_name": "Bank Marketing Conversion Prediction",
            "model_name": self.model_name,
            "artifact_type": self.artifact_type,
            "threshold": self.threshold,
            "primary_metric": "F1",
            "duration_removed": not bool(self.artifact.get("include_duration", False)),
            "message": "Operational model uses the balanced dataset without duration to avoid leakage.",
        }


@lru_cache(maxsize=1)
def get_prediction_service() -> PredictionService:
    """Load the model artifact once per process."""
    return PredictionService.load()

