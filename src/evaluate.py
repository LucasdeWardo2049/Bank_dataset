"""Small CLI to inspect final recommendation CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECOMMENDATION = PROJECT_ROOT / "outputs" / "final_model_recommendation_without_duration.csv"


def load_recommendations(path: Path = DEFAULT_RECOMMENDATION) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Recommendation file not found: {path}")
    return pd.read_csv(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect final model recommendations.")
    parser.add_argument("--path", type=Path, default=DEFAULT_RECOMMENDATION)
    args = parser.parse_args()

    recommendations = load_recommendations(args.path)
    columns = [
        "Recommendation Type",
        "Modelo",
        "Scoring",
        "Calibrated",
        "Threshold",
        "Precision",
        "Recall",
        "F1",
        "ROC-AUC",
        "Average Precision",
        "Cost",
    ]
    print(recommendations[[col for col in columns if col in recommendations.columns]].to_string(index=False))


if __name__ == "__main__":
    main()

