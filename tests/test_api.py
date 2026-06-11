from fastapi.testclient import TestClient

from src.app.main import app


client = TestClient(app)


def test_root_endpoint_returns_model_metadata():
    response = client.get("/")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["project_name"] == "Bank Marketing Conversion Prediction"
    assert body["duration_removed"] is True
    assert body["artifact_path"].endswith("best_model.joblib")
    assert body["feature_count"] > 0
    assert 0.0 <= body["threshold"] <= 1.0


def test_reload_model_endpoint_returns_current_model_metadata():
    response = client.post("/reload-model")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["artifact_path"].endswith("best_model.joblib")
    assert body["feature_count"] > 0


def test_openapi_schema_does_not_expose_duration_input():
    response = client.get("/openapi.json")

    assert response.status_code == 200
    schema = response.json()
    input_properties = schema["components"]["schemas"]["BankMarketingInput"]["properties"]
    assert "duration" not in input_properties


def test_predict_endpoint_returns_expected_shape():
    response = client.post(
        "/predict",
        json={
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
            "duration": 1000,
            "extra": "ignored",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["positive_probability"] <= 1.0
    assert 0.0 <= body["threshold"] <= 1.0
    assert body["predicted_class"] in {0, 1}
    assert body["predicted_label"] in {"yes", "no"}

