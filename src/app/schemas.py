"""Pydantic schemas for the prediction API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

try:
    from pydantic import ConfigDict
except ImportError:  # pragma: no cover - pydantic v1 fallback
    ConfigDict = None


BANK_MARKETING_EXAMPLE = {
    "age": 41,
    "job": "technician",
    "marital": "married",
    "education": "secondary",
    "default": "no",
    "balance": 1270,
    "housing": "yes",
    "loan": "no",
    "contact": "cellular",
    "day": 5,
    "month": "may",
    "campaign": 1,
    "pdays": -1,
    "previous": 0,
    "poutcome": "unknown",
}


class BankMarketingInput(BaseModel):
    """Input payload for one bank marketing customer."""

    age: int = Field(40, ge=18, le=100)
    job: str = "unknown"
    marital: str = "married"
    education: str = "secondary"
    default: str = "no"
    balance: float = 0.0
    housing: str = "no"
    loan: str = "no"
    contact: str = "unknown"
    day: int = Field(5, ge=1, le=31)
    month: str = "may"
    campaign: int = Field(1, ge=0)
    pdays: int = -1
    previous: int = Field(0, ge=0)
    poutcome: str = "unknown"
    duration: float | None = Field(
        None,
        description="Ignored by the operational model to avoid leakage.",
    )

    if ConfigDict is not None:
        model_config = ConfigDict(extra="ignore", json_schema_extra={"example": BANK_MARKETING_EXAMPLE})
    else:
        class Config:
            extra = "ignore"
            schema_extra = {"example": BANK_MARKETING_EXAMPLE}


class PredictionResponse(BaseModel):
    """Prediction output returned by POST /predict."""

    positive_probability: float
    threshold: float
    predicted_class: int
    predicted_label: str
    explanation: str
    model_name: str
    artifact_type: str
    duration_removed: bool


class HealthResponse(BaseModel):
    """Application metadata returned by GET /."""

    status: str
    project_name: str
    model_name: str
    artifact_type: str
    threshold: float
    primary_metric: str
    duration_removed: bool
    message: str


class ErrorResponse(BaseModel):
    """Simple error response shape."""

    detail: str | dict[str, Any]
