"""Feature engineering and column alignment for inference."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .config import (
    AGE_GROUP_BINS,
    AGE_GROUP_LABELS,
    BINARY_CUSTOMER_COLUMNS,
    CATEGORICAL_CUSTOMER_COLUMNS,
    DEFAULT_CUSTOMER_VALUES,
    DROPPED_INFERENCE_COLUMNS,
    NUMERIC_CUSTOMER_COLUMNS,
    TEXT_CUSTOMER_COLUMNS,
)
from .types import BankModelArtifact, CustomerPayload, CustomerPayloadBatch


REFERENCE_NOTEBOOK_CATEGORICAL_COLUMNS = (
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
)
REFERENCE_NOTEBOOK_DROPPED_COLUMNS = (
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day",
    "poutcome",
)


def normalize_columns_and_text(raw_customer_frame: pd.DataFrame) -> pd.DataFrame:
    """Strip column names and lowercase text values."""
    normalized_frame = raw_customer_frame.copy()
    normalized_frame.columns = normalized_frame.columns.astype(str).str.strip()
    for column_name in text_columns_in_frame(normalized_frame):
        normalized_frame[column_name] = normalized_frame[column_name].astype("string").str.strip().str.lower()
    return normalized_frame


def text_columns_in_frame(customer_frame: pd.DataFrame) -> list[str]:
    """Return object/string columns in a frame."""
    return [
        column_name
        for column_name in customer_frame.columns
        if pd.api.types.is_object_dtype(customer_frame[column_name])
        or pd.api.types.is_string_dtype(customer_frame[column_name])
    ]


def customer_records_frame(raw_customer_payload: CustomerPayloadBatch) -> pd.DataFrame:
    """Build a normalized frame from one or more payload records."""
    records = [raw_customer_payload] if isinstance(raw_customer_payload, dict) else list(raw_customer_payload)
    return normalize_columns_and_text(pd.DataFrame(records))


def add_missing_customer_defaults(customer_frame: pd.DataFrame) -> pd.DataFrame:
    """Fill absent request columns with operational defaults."""
    completed_frame = customer_frame.copy()
    for column_name, default_value in DEFAULT_CUSTOMER_VALUES.items():
        if column_name not in completed_frame.columns:
            completed_frame[column_name] = default_value
    return completed_frame


def drop_leakage_and_target_columns(customer_frame: pd.DataFrame) -> pd.DataFrame:
    """Remove target and leakage columns from inference input."""
    removable_columns = [column_name for column_name in DROPPED_INFERENCE_COLUMNS if column_name in customer_frame.columns]
    return customer_frame.drop(columns=removable_columns)


def coerce_numeric_columns(customer_frame: pd.DataFrame) -> pd.DataFrame:
    """Coerce numeric request fields with safe defaults."""
    coerced_frame = customer_frame.copy()
    for column_name in NUMERIC_CUSTOMER_COLUMNS:
        default_value = DEFAULT_CUSTOMER_VALUES[column_name]
        coerced_frame[column_name] = pd.to_numeric(coerced_frame[column_name], errors="coerce").fillna(default_value)
    return coerced_frame


def normalize_text_columns(customer_frame: pd.DataFrame) -> pd.DataFrame:
    """Fill and normalize known text fields."""
    normalized_frame = customer_frame.copy()
    for column_name in TEXT_CUSTOMER_COLUMNS:
        default_value = str(DEFAULT_CUSTOMER_VALUES[column_name])
        normalized_frame[column_name] = normalized_frame[column_name].fillna(default_value).astype("string").str.strip().str.lower()
    return normalized_frame


def coerce_yes_no_values(customer_series: pd.Series) -> pd.Series:
    """Map yes/no-like values to 1/0."""
    normalized_values = customer_series.astype("string").str.strip().str.lower()
    yes_no_mapping = {"yes": 1, "y": 1, "true": 1, "1": 1, "no": 0, "n": 0, "false": 0, "0": 0}
    return normalized_values.map(yes_no_mapping).fillna(0).astype(int)


def coerce_binary_columns(customer_frame: pd.DataFrame, binary_columns: Sequence[str]) -> pd.DataFrame:
    """Coerce known binary customer columns."""
    coerced_frame = customer_frame.copy()
    for column_name in binary_columns:
        if column_name in coerced_frame.columns:
            coerced_frame[column_name] = coerce_yes_no_values(coerced_frame[column_name])
    return coerced_frame


def add_non_leaking_features(customer_frame: pd.DataFrame) -> pd.DataFrame:
    """Create the same no-leakage features used by the final notebook."""
    featured_frame = customer_frame.copy()
    featured_frame["was_previously_contacted"] = (featured_frame["pdays"] != -1).astype(int)
    featured_frame["campaign_log"] = np.log1p(featured_frame["campaign"].clip(lower=0))
    featured_frame["balance_log_signed"] = np.sign(featured_frame["balance"]) * np.log1p(np.abs(featured_frame["balance"]))
    featured_frame["age_group"] = pd.cut(
        featured_frame["age"],
        bins=list(AGE_GROUP_BINS),
        labels=list(AGE_GROUP_LABELS),
        include_lowest=True,
    ).astype("string")
    return featured_frame


def encode_categorical_columns(customer_frame: pd.DataFrame, categorical_columns: Sequence[str]) -> pd.DataFrame:
    """One-hot encode categorical inference fields."""
    available_columns = [column_name for column_name in categorical_columns if column_name in customer_frame.columns]
    encoded_frame = pd.get_dummies(customer_frame, columns=available_columns, prefix=available_columns, drop_first=False)
    bool_columns = encoded_frame.select_dtypes(include=["bool"]).columns
    encoded_frame[bool_columns] = encoded_frame[bool_columns].astype(int)
    return encoded_frame


def artifact_feature_columns(bank_model_artifact: BankModelArtifact) -> list[str]:
    """Return validated feature columns from the artifact."""
    feature_columns = artifact_string_columns(bank_model_artifact, "feature_columns", ())
    if feature_columns:
        return feature_columns
    raise ValueError("Invalid artifact key feature_columns: got empty list. Expected non-empty list[str].")


def artifact_string_columns(
    bank_model_artifact: BankModelArtifact,
    artifact_key: str,
    fallback_columns: Sequence[str],
) -> list[str]:
    """Return a validated list of string columns from an artifact key."""
    column_value = bank_model_artifact.get(artifact_key, list(fallback_columns))
    if isinstance(column_value, list) and all(isinstance(column_name, str) for column_name in column_value):
        return column_value
    raise TypeError(
        f"Invalid artifact key {artifact_key}: got {column_value!r}. "
        "Expected list[str] with at least one trained feature column when required."
    )


def prepare_features(raw_customer_payload: CustomerPayloadBatch, bank_model_artifact: BankModelArtifact) -> pd.DataFrame:
    """Convert API records to the exact feature matrix expected by the artifact."""
    if bank_model_artifact.get("preprocessing") == "reference_notebook":
        return prepare_reference_notebook_features(raw_customer_payload, bank_model_artifact)

    customer_frame = customer_records_frame(raw_customer_payload)
    customer_frame = add_missing_customer_defaults(customer_frame)
    customer_frame = drop_leakage_and_target_columns(customer_frame)
    customer_frame = coerce_numeric_columns(customer_frame)
    customer_frame = normalize_text_columns(customer_frame)
    binary_columns = artifact_string_columns(bank_model_artifact, "binary_columns", BINARY_CUSTOMER_COLUMNS)
    categorical_columns = artifact_string_columns(bank_model_artifact, "categorical_columns", CATEGORICAL_CUSTOMER_COLUMNS)
    customer_frame = coerce_binary_columns(customer_frame, binary_columns)
    customer_frame = add_non_leaking_features(customer_frame)
    encoded_frame = encode_categorical_columns(customer_frame, categorical_columns)
    return encoded_frame.reindex(columns=artifact_feature_columns(bank_model_artifact), fill_value=0)


def prepare_reference_notebook_features(
    raw_customer_payload: CustomerPayloadBatch,
    bank_model_artifact: BankModelArtifact,
) -> pd.DataFrame:
    """Prepare features with the same simple transformations used in the reference notebook."""
    customer_frame = customer_records_frame(raw_customer_payload)
    customer_frame = add_missing_customer_defaults(customer_frame)
    customer_frame = drop_leakage_and_target_columns(customer_frame)
    customer_frame = coerce_numeric_columns(customer_frame)
    customer_frame = normalize_text_columns(customer_frame)
    customer_frame["pdays2"] = customer_frame["pdays"].apply(reference_pdays_flag)

    categorical_columns = artifact_string_columns(
        bank_model_artifact,
        "categorical_columns",
        REFERENCE_NOTEBOOK_CATEGORICAL_COLUMNS,
    )
    available_categorical_columns = [column_name for column_name in categorical_columns if column_name in customer_frame.columns]
    if available_categorical_columns:
        encoded_frame = pd.concat([customer_frame, pd.get_dummies(customer_frame[available_categorical_columns])], axis=1)
    else:
        encoded_frame = customer_frame.copy()
    bool_columns = encoded_frame.select_dtypes(include=["bool"]).columns
    encoded_frame[bool_columns] = encoded_frame[bool_columns].astype(int)

    dropped_columns = artifact_string_columns(
        bank_model_artifact,
        "dropped_columns",
        REFERENCE_NOTEBOOK_DROPPED_COLUMNS,
    )
    removable_columns = [column_name for column_name in dropped_columns if column_name in encoded_frame.columns]
    encoded_frame = encoded_frame.drop(columns=removable_columns)
    encoded_frame = encoded_frame.drop(
        columns=[column_name for column_name in ("deposit", "depositNew", "deposit_no", "deposit_yes", "duration", "y") if column_name in encoded_frame.columns]
    )
    return encoded_frame.reindex(columns=artifact_feature_columns(bank_model_artifact), fill_value=0)


def reference_pdays_flag(pdays: object) -> int:
    """Return the reference notebook pdays2 flag."""
    return 0 if float(pdays) == -1 else 1
