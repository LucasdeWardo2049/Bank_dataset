"""Training entrypoint placeholder for the notebook-to-script migration.

The current production deployment does not train a model. It loads the final
artifact exported by notebooks/EDA_Modeling.ipynb. This module documents the
future split of the reference-notebook pipeline.
"""

from __future__ import annotations

import argparse


def training_stages() -> list[str]:
    """Return planned notebook-to-script training stages."""
    return [
        "load raw data",
        "normalize column names and text values",
        "remove duration before modeling",
        "one-hot encode categorical columns with pandas.get_dummies",
        "create pdays2 and depositNew",
        "split train/test with test_size=0.2, stratify=Y and random_state=100",
        "train 9 machine learning models and the PyTorch DNN",
        "compare models with StratifiedKFold n_splits=5",
        "select the best model by mean F1",
        "infer the operational threshold from the selected model",
        "export models/best_model.joblib",
    ]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Training pipeline placeholder.")
    parser.add_argument("--dry-run", action="store_true", help="Show the intended training stages.")
    return parser.parse_args()


def print_training_stages(stages: list[str]) -> None:
    """Print planned training stages."""
    for index, stage in enumerate(stages, start=1):
        print(f"{index}. {stage}")


def main() -> None:
    args = parse_args()
    if args.dry_run:
        print_training_stages(training_stages())
        return
    raise SystemExit(
        "Training is managed in notebooks/EDA_Modeling.ipynb. "
        "Run with --dry-run to see the migration stages."
    )


if __name__ == "__main__":
    main()

