from src.app.config import DEFAULT_CUSTOMER_VALUES
from src.app.features import prepare_features
from src.app.inference import get_prediction_service
from src.app.predict import DEFAULT_INPUT_VALUES


def test_prepare_features_aligns_to_artifact_columns_with_missing_and_extra_fields():
    service = get_prediction_service()
    payload = {
        "age": 41,
        "job": "technician",
        "balance": 1270,
        "campaign": 1,
        "unknown_extra_column": "ignored",
    }

    features = prepare_features(payload, service.artifact)

    assert list(features.columns) == service.artifact["feature_columns"]
    assert features.shape == (1, len(service.artifact["feature_columns"]))
    assert "unknown_extra_column" not in features.columns
    assert "duration" not in features.columns


def test_default_input_values_cover_required_operational_fields():
    expected = {
        "age",
        "job",
        "marital",
        "education",
        "default",
        "balance",
        "housing",
        "loan",
        "contact",
        "day",
        "month",
        "campaign",
        "pdays",
        "previous",
        "poutcome",
    }
    assert expected.issubset(DEFAULT_CUSTOMER_VALUES)


def test_predict_module_keeps_backward_compatible_exports():
    assert DEFAULT_INPUT_VALUES == DEFAULT_CUSTOMER_VALUES

