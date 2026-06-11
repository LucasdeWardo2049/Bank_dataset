"""Load and validate the model artifact used for serving."""

from __future__ import annotations

import json
import os
from pathlib import Path

from joblib import load

from .config import (
    DEFAULT_CONVERSION_THRESHOLD,
    EXPECTED_ARTIFACT_KEYS,
    MODEL_ARTIFACT_PATH,
    MODEL_METADATA_PATH,
    THRESHOLD_PATH,
)
from .types import BankModelArtifact, LoadedArtifact, ModelMetadata


def artifact_candidates() -> tuple[Path, ...]:
    """Return artifact search paths ordered by precedence."""
    env_path = os.getenv("MODEL_ARTIFACT_PATH")
    optional_env_path = (Path(env_path),) if env_path else ()
    return (*optional_env_path, MODEL_ARTIFACT_PATH)


def resolve_artifact_path() -> Path:
    """Find the first available model artifact path."""
    for candidate_path in artifact_candidates():
        if candidate_path.exists():
            return candidate_path
    searched_paths = ", ".join(str(path) for path in artifact_candidates())
    raise FileNotFoundError(
        f"Model artifact not found. Searched paths: [{searched_paths}]. "
        "Expected a joblib artifact exported from the final notebook."
    )


def load_json_object(json_path: Path) -> dict[str, object]:
    """Load a JSON object, returning an empty dict when the file is absent."""
    if not json_path.exists():
        return {}
    with json_path.open("r", encoding="utf-8") as json_file:
        loaded_json = json.load(json_file)
    if isinstance(loaded_json, dict):
        return loaded_json
    raise TypeError(f"Invalid JSON at {json_path}: expected object, got {type(loaded_json).__name__}.")


def load_model_metadata() -> ModelMetadata:
    """Load deploy metadata."""
    return ModelMetadata(**load_json_object(MODEL_METADATA_PATH))


def load_threshold_config() -> dict[str, object]:
    """Load threshold config."""
    return load_json_object(THRESHOLD_PATH)


def validate_artifact(raw_artifact: object, artifact_path: Path) -> BankModelArtifact:
    """Validate the minimum artifact shape expected by the serving code."""
    if not isinstance(raw_artifact, dict):
        raise TypeError(
            f"Invalid artifact at {artifact_path}: expected dict with keys "
            f"{EXPECTED_ARTIFACT_KEYS}, got {type(raw_artifact).__name__}."
        )
    missing_keys = [key for key in EXPECTED_ARTIFACT_KEYS if key not in raw_artifact]
    if missing_keys:
        raise ValueError(
            f"Invalid artifact at {artifact_path}: missing keys {missing_keys}. "
            f"Expected keys include {EXPECTED_ARTIFACT_KEYS}."
        )
    artifact_type = str(raw_artifact.get("artifact_type", "single_model"))
    if artifact_type == "single_model" and "model" not in raw_artifact:
        raise ValueError(f"Invalid artifact at {artifact_path}: single_model artifacts must include key 'model'.")
    if artifact_type == "torch_dnn":
        missing_torch_keys = [key for key in ("architecture", "state_dict", "scaler") if key not in raw_artifact]
        if missing_torch_keys:
            raise ValueError(
                f"Invalid artifact at {artifact_path}: torch_dnn artifacts must include keys "
                f"{missing_torch_keys}."
            )
    return BankModelArtifact(**raw_artifact)


def load_bank_model_artifact(artifact_path: str | Path | None = None) -> LoadedArtifact:
    """Load and validate the bank model artifact."""
    resolved_path = Path(artifact_path) if artifact_path else resolve_artifact_path()
    raw_artifact = load(resolved_path)
    return LoadedArtifact(artifact=validate_artifact(raw_artifact, resolved_path), artifact_path=resolved_path)


def resolve_threshold(bank_model_artifact: BankModelArtifact, metadata: ModelMetadata) -> float:
    """Resolve the conversion threshold from artifact, config, metadata, or default."""
    threshold_config = load_threshold_config()
    threshold_value = (
        bank_model_artifact.get("threshold")
        or threshold_config.get("threshold")
        or metadata.get("threshold")
        or DEFAULT_CONVERSION_THRESHOLD
    )
    return float(threshold_value)
