import pytest

from deep_learning.explain import explain_prediction_shap
from deep_learning.predict import predict_diabetes_risk, validate_input_features


def test_validate_input_features_rejects_out_of_range():
    bad_data = {
        "gender": "Female",
        "age": 150,
        "hypertension": 0,
        "heart_disease": 0,
        "smoking_history": "never",
        "bmi": 24.5,
        "HbA1c_level": 5.5,
        "blood_glucose_level": 100,
    }
    with pytest.raises(ValueError):
        validate_input_features(bad_data)


def test_predict_diabetes_risk_returns_valid_schema():
    sample = {
        "gender": "Female",
        "age": 55,
        "hypertension": 1,
        "heart_disease": 0,
        "smoking_history": "never",
        "bmi": 30.2,
        "HbA1c_level": 7.2,
        "blood_glucose_level": 200,
    }
    res = predict_diabetes_risk(sample)
    assert res["status"] == "success"
    assert res["prediction"] in (0, 1)
    assert 0.0 <= res["probability"] <= 1.0
    assert res["model_version"] == "v1"
    assert len(res["limitations"]) > 0


def test_explain_prediction_shap_aggregates_8_features():
    sample = {
        "gender": "Female",
        "age": 55,
        "hypertension": 1,
        "heart_disease": 0,
        "smoking_history": "never",
        "bmi": 30.2,
        "HbA1c_level": 7.2,
        "blood_glucose_level": 200,
    }
    exp = explain_prediction_shap(sample, nsamples=40)
    assert "contributions" in exp
    assert len(exp["contributions"]) == 8
    assert all("shap_value" in c and "direction" in c for c in exp["contributions"])
