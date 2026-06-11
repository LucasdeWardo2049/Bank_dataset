"""Validate the notebook artifact and write deploy metadata files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Mapping

from joblib import dump, load

from src.app.config import MODEL_ARTIFACT_PATH, MODELS_DIR
from src.app.model_artifact import validate_artifact
from src.app.types import BankModelArtifact, ModelMetadata


def write_json_object(json_path: Path, payload: Mapping[str, object]) -> None:
    """Write a mapping as formatted JSON."""
    with json_path.open("w", encoding="utf-8") as json_file:
        json.dump(payload, json_file, indent=2, ensure_ascii=False)


def artifact_threshold(bank_model_artifact: BankModelArtifact) -> float:
    """Return the model threshold as float."""
    return float(bank_model_artifact.get("threshold", 0.5))


def selected_recommendation(bank_model_artifact: BankModelArtifact) -> Mapping[str, object]:
    """Return selected model recommendation metadata."""
    return bank_model_artifact.get("selected_recommendation", {})


def build_model_metadata(bank_model_artifact: BankModelArtifact) -> ModelMetadata:
    """Build deployment metadata from the validated artifact."""
    selected_model = selected_recommendation(bank_model_artifact)
    return ModelMetadata(
        project_name="Bank Marketing Conversion Prediction",
        problem_type="binary_classification",
        target=str(bank_model_artifact.get("target_column", "y")),
        artifact_type=str(bank_model_artifact.get("artifact_type", "single_model")),
        model_name=str(selected_model.get("Modelo", "unknown")),
        primary_metric="F1",
        threshold=artifact_threshold(bank_model_artifact),
        include_duration=bool(bank_model_artifact.get("include_duration", False)),
        protocol=str(bank_model_artifact.get("protocol", "reference_notebook_without_duration")),
        selected_recommendation=selected_model,
        feature_engineering=list(bank_model_artifact.get("feature_engineering", [])),
    )


def export_model_files(source: Path = MODEL_ARTIFACT_PATH, models_dir: Path = MODELS_DIR) -> ModelMetadata:
    """Validate the final notebook artifact and split metadata JSON files for deployment."""
    if not source.exists():
        raise FileNotFoundError(f"Notebook artifact not found: {source}. Expected models/best_model.joblib.")

    bank_model_artifact = validate_artifact(load(source), source)
    models_dir.mkdir(parents=True, exist_ok=True)
    destination = models_dir / "best_model.joblib"
    if source.resolve() != destination.resolve():
        dump(bank_model_artifact, destination)

    write_json_object(models_dir / "feature_columns.json", {"feature_columns": bank_model_artifact.get("feature_columns", [])})
    write_json_object(models_dir / "threshold.json", {"threshold": artifact_threshold(bank_model_artifact)})

    metadata = build_model_metadata(bank_model_artifact)
    write_json_object(models_dir / "model_metadata.json", metadata)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate models/best_model.joblib and export deploy metadata.")
    parser.add_argument("--source", type=Path, default=MODEL_ARTIFACT_PATH)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()

    metadata = export_model_files(args.source, args.models_dir)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
