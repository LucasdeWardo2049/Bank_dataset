from src.app.inference import get_prediction_service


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
    assert result["threshold"] == 0.39
    assert result["predicted_class"] in {0, 1}
    assert result["predicted_label"] in {"yes", "no"}
    assert result["duration_removed"] is True

