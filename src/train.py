"""Training entrypoint placeholder for the notebook-to-script migration.

The current production deployment does not train a model. It loads the final
artifact exported by notebooks/EDA_Modeling.ipynb. This module documents the
future split of the training pipeline and intentionally avoids changing the
validated notebook results.
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Training pipeline placeholder.")
    parser.add_argument("--dry-run", action="store_true", help="Show the intended training stages.")
    args = parser.parse_args()

    stages = [
        "load raw data",
        "clean columns and values",
        "create target y from deposit",
        "build balanced sample",
        "remove duration for the operational protocol",
        "create non-leaking features",
        "split train/test with stratify=y and random_state=42",
        "tune final candidates with cv=5",
        "calibrate finalist probabilities",
        "select threshold by F1/cost",
        "export presentation_final_model.joblib",
    ]
    if args.dry_run:
        for index, stage in enumerate(stages, start=1):
            print(f"{index}. {stage}")
        return

    raise SystemExit(
        "Training is still managed in notebooks/EDA_Modeling.ipynb. "
        "Run with --dry-run to see the migration stages."
    )


if __name__ == "__main__":
    main()

