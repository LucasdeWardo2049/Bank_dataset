"""Application constants and filesystem paths."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROJECT_NAME = "Bank Marketing Conversion Prediction"
PRIMARY_METRIC = "F1"
DEFAULT_CONVERSION_THRESHOLD = 0.39

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_ARTIFACT_PATH = MODELS_DIR / "best_model.joblib"
THRESHOLD_PATH = MODELS_DIR / "threshold.json"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
OUTPUT_ARTIFACT_PATH = PROJECT_ROOT / "outputs" / "model_artifacts" / "presentation_final_model.joblib"

DEFAULT_CUSTOMER_VALUES: dict[str, str | int | float] = {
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

NUMERIC_CUSTOMER_COLUMNS = ("age", "balance", "day", "campaign", "pdays", "previous")
TEXT_CUSTOMER_COLUMNS = ("job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome")
BINARY_CUSTOMER_COLUMNS = ("default", "housing", "loan")
CATEGORICAL_CUSTOMER_COLUMNS = ("job", "marital", "education", "contact", "month", "poutcome", "age_group")
DROPPED_INFERENCE_COLUMNS = ("duration", "deposit", "y")

AGE_GROUP_BINS = (17, 29, 39, 49, 59, float("inf"))
AGE_GROUP_LABELS = ("18-29", "30-39", "40-49", "50-59", "60+")

EXPECTED_ARTIFACT_KEYS = ("artifact_type", "feature_columns", "threshold")

