"""Inspect the model artifact exported by notebooks/EDA_Modeling.ipynb."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from joblib import load

from src.app.config import MODEL_ARTIFACT_PATH
from src.app.model_artifact import validate_artifact


SUMMARY_COLUMNS = ["Modelo", "Precision_mean", "Recall_mean", "F1_mean", "Kappa_mean"]
THRESHOLD_COLUMNS = ["Threshold", "Precision", "Recall", "F1", "Kappa", "Yes_previsto_pct"]


def load_artifact(path: Path = MODEL_ARTIFACT_PATH) -> dict[str, object]:
    """Load and validate the notebook-exported joblib artifact."""
    return dict(validate_artifact(load(path), path))


def cv_results_table(artifact: dict[str, object]) -> pd.DataFrame:
    """Return the cross-validation table saved by the notebook."""
    table = pd.DataFrame(artifact.get("cv_results", []))
    if table.empty:
        return table
    available_columns = [column for column in SUMMARY_COLUMNS if column in table.columns]
    return table[available_columns].sort_values("F1_mean", ascending=False).reset_index(drop=True)


def threshold_results_table(artifact: dict[str, object], top: int = 10) -> pd.DataFrame:
    """Return the best threshold rows saved by the notebook."""
    table = pd.DataFrame(artifact.get("threshold_results", []))
    if table.empty:
        return table
    available_columns = [column for column in THRESHOLD_COLUMNS if column in table.columns]
    return table[available_columns].sort_values("F1", ascending=False).head(top).reset_index(drop=True)


def print_artifact_summary(artifact: dict[str, object], top_thresholds: int) -> None:
    """Print selected model, threshold, CV results and threshold results."""
    selected = artifact.get("selected_recommendation", {})
    selected_model = selected.get("Modelo", "unknown") if isinstance(selected, dict) else "unknown"

    print(f"Artifact type: {artifact.get('artifact_type', 'unknown')}")
    print(f"Protocol: {artifact.get('protocol', 'unknown')}")
    print(f"Selected model: {selected_model}")
    print(f"Threshold: {float(artifact.get('threshold', 0.5)):.3f}")
    print(f"Feature count: {len(artifact.get('feature_columns', []))}")

    cv_table = cv_results_table(artifact)
    if not cv_table.empty:
        print("\nCross-validation results:")
        print(cv_table.round(3).to_string(index=False))

    threshold_table = threshold_results_table(artifact, top=top_thresholds)
    if not threshold_table.empty:
        print("\nTop threshold candidates:")
        print(threshold_table.round(3).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect models/best_model.joblib exported by the notebook.")
    parser.add_argument("--artifact", type=Path, default=MODEL_ARTIFACT_PATH)
    parser.add_argument("--top-thresholds", type=int, default=10)
    args = parser.parse_args()

    print_artifact_summary(load_artifact(args.artifact), args.top_thresholds)


if __name__ == "__main__":
    main()
