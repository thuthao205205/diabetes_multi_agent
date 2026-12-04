import os
from functools import lru_cache
from pathlib import Path
from typing import Any

os.environ.setdefault("KERAS_HOME", str(Path(__file__).resolve().parent.parent / ".keras_cache"))

import joblib
import pandas as pd
import tensorflow as tf

from config.config import MODELS_DIR
from deep_learning.preprocess import ALL_FEATURES
from utils.helpers import load_json


@lru_cache(maxsize=1)
def _load_artifacts(models_dir: str = str(MODELS_DIR)) -> tuple[tf.keras.Model, Any, dict[str, Any]]:
    base = Path(models_dir)
    model = tf.keras.models.load_model(base / "diabetes_model.keras")
    preprocessor = joblib.load(base / "preprocessor.pkl")
    metadata = load_json(base / "model_metadata.json")
    return model, preprocessor, metadata


def validate_input_features(features: dict[str, Any]) -> dict[str, Any]:
    """Validate required fields, types, and physiological bounds."""
    missing = [f for f in ALL_FEATURES if f not in features]
    if missing:
        raise ValueError(f"Thiếu các trường dữ liệu bắt buộc: {missing}")

    age = float(features["age"])
    bmi = float(features["bmi"])
    hba1c = float(features["HbA1c_level"])
    glucose = float(features["blood_glucose_level"])
    hypertension = int(features["hypertension"])
    heart_disease = int(features["heart_disease"])
    gender = str(features["gender"]).strip()
    smoking_history = str(features["smoking_history"]).strip()

    if not (0 < age <= 120):
        raise ValueError("Tuổi (age) phải nằm trong khoảng 0 - 120.")
    if not (10 <= bmi <= 100):
        raise ValueError("Chỉ số BMI phải nằm trong khoảng 10 - 100.")
    if not (2.0 <= hba1c <= 20.0):
        raise ValueError("Chỉ số HbA1c phải nằm trong khoảng 2.0 - 20.0 (%).")
    if not (30 <= glucose <= 600):
        raise ValueError("Đường huyết (blood_glucose_level) phải nằm trong khoảng 30 - 600 mg/dL.")
    if hypertension not in (0, 1):
        raise ValueError("hypertension phải là 0 hoặc 1.")
    if heart_disease not in (0, 1):
        raise ValueError("heart_disease phải là 0 hoặc 1.")

    return {
        "gender": gender,
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "smoking_history": smoking_history,
        "bmi": bmi,
        "HbA1c_level": hba1c,
        "blood_glucose_level": glucose,
    }


def predict_diabetes_risk(features: dict[str, Any], models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    """Run preprocessing + Deep Learning inference for a single patient record."""
    cleaned = validate_input_features(features)
    model, preprocessor, metadata = _load_artifacts(str(models_dir))

    df = pd.DataFrame([cleaned], columns=ALL_FEATURES)
    X_proc = preprocessor.transform(df)
    prob = float(model.predict(X_proc, verbose=0).ravel()[0])
    threshold = float(metadata.get("recommended_threshold", 0.5))
    prediction = int(prob >= threshold)

    return {
        "prediction": prediction,
        "probability": round(prob, 4),
        "threshold": threshold,
        "model_version": metadata.get("model_version", "v1"),
        "status": "success",
        "limitations": metadata.get("limitations", []),
    }
