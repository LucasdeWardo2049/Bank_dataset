from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.app.inference import PredictionService, get_prediction_service
from src.app.torch_dnn import BankDNN


def test_prediction_service_returns_thresholded_prediction():
    service = get_prediction_service()
    result = service.predict(
        {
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
            "duration": 999,
        }
    )

    assert 0.0 <= result["positive_probability"] <= 1.0
    assert 0.0 <= result["threshold"] <= 1.0
    assert result["predicted_class"] in {0, 1}
    assert result["predicted_label"] in {"yes", "no"}
    assert result["duration_removed"] is True


def test_prediction_service_supports_torch_dnn_artifact():
    feature_columns = ["age", "balance", "campaign", "pdays", "previous", "pdays2"]
    training_frame = pd.DataFrame(
        [
            {"age": 40, "balance": 0, "campaign": 1, "pdays": -1, "previous": 0, "pdays2": 0},
            {"age": 60, "balance": 1000, "campaign": 2, "pdays": 10, "previous": 1, "pdays2": 1},
        ],
        columns=feature_columns,
    )
    scaler = StandardScaler().fit(training_frame)
    model = BankDNN(input_size=len(feature_columns), hidden_1=4, hidden_2=3, output_size=1)

    artifact = {
        "artifact_type": "torch_dnn",
        "preprocessing": "reference_notebook",
        "architecture": {
            "input_layer": len(feature_columns),
            "hidden_layer_1": 4,
            "hidden_layer_2": 3,
            "output_layer": 1,
        },
        "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "scaler": scaler,
        "feature_columns": feature_columns,
        "threshold": 0.5,
        "selected_recommendation": {"Modelo": "DNN"},
        "include_duration": False,
        "categorical_columns": [],
        "dropped_columns": [],
    }
    service = PredictionService(artifact, Path("dummy.joblib"), {})

    result = service.predict({"age": 41, "balance": 1270, "campaign": 1, "pdays": -1, "previous": 0})

    assert 0.0 <= result["positive_probability"] <= 1.0
    assert result["artifact_type"] == "torch_dnn"
    assert result["model_name"] == "DNN"
    assert result["predicted_class"] in {0, 1}

