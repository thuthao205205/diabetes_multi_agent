from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap

from config.config import MODELS_DIR, TRAINING_DATA_PATH
from deep_learning.predict import _load_artifacts, validate_input_features
from deep_learning.preprocess import ALL_FEATURES
from utils.logger import get_logger

logger = get_logger(__name__)

FEATURE_DISPLAY_NAMES = {
    "HbA1c_level": "HbA1c (%)",
    "blood_glucose_level": "Đường huyết (mg/dL)",
    "age": "Tuổi",
    "bmi": "Chỉ số BMI",
    "hypertension": "Tăng huyết áp",
    "heart_disease": "Bệnh tim mạch",
    "gender": "Giới tính",
    "smoking_history": "Tiền sử hút thuốc",
}


def _get_or_create_background(
    preprocessor: Any,
    models_dir: Path = MODELS_DIR,
    csv_path: Path = TRAINING_DATA_PATH,
    sample_size: int = 40,
) -> np.ndarray:
    bg_path = models_dir / "shap_background.npy"
    if bg_path.exists():
        return np.load(bg_path)

    if csv_path.exists():
        df = pd.read_csv(csv_path, usecols=ALL_FEATURES).dropna()
        sample_df = df.sample(n=min(sample_size, len(df)), random_state=42)
        bg = preprocessor.transform(sample_df).astype(np.float32)
        models_dir.mkdir(parents=True, exist_ok=True)
        np.save(bg_path, bg)
        return bg

    n_out = len(preprocessor.get_feature_names_out())
    return np.zeros((1, n_out), dtype=np.float32)


@lru_cache(maxsize=1)
def _get_explainer(models_dir: str = str(MODELS_DIR)) -> tuple[shap.KernelExplainer, list[str]]:
    base = Path(models_dir)
    model, preprocessor, _ = _load_artifacts(str(base))
    bg = _get_or_create_background(preprocessor, models_dir=base)
    feature_names_out = list(preprocessor.get_feature_names_out())

    def predict_fn(x: np.ndarray) -> np.ndarray:
        return model.predict(x, verbose=0).ravel()

    explainer = shap.KernelExplainer(predict_fn, bg)
    return explainer, feature_names_out


def _map_encoded_to_original(encoded_name: str) -> str:
    # ColumnTransformer prefixes names with 'num__' or 'cat__'
    raw = encoded_name.split("__", 1)[-1]
    for orig in ALL_FEATURES:
        if raw == orig or raw.startswith(f"{orig}_"):
            return orig
    return raw


def explain_prediction_shap(
    features: dict[str, Any],
    models_dir: Path = MODELS_DIR,
    nsamples: int = 80,
) -> dict[str, Any]:
    """Compute aggregated SHAP feature contributions for a single prediction."""
    cleaned = validate_input_features(features)
    _, preprocessor, _ = _load_artifacts(str(models_dir))
    explainer, encoded_names = _get_explainer(str(models_dir))

    df = pd.DataFrame([cleaned], columns=ALL_FEATURES)
    x_proc = preprocessor.transform(df).astype(np.float32)

    shap_vals = explainer.shap_values(x_proc, nsamples=nsamples, silent=True)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[0]
    shap_row = np.asarray(shap_vals).ravel()

    aggregated: dict[str, float] = {f: 0.0 for f in ALL_FEATURES}
    for enc_name, val in zip(encoded_names, shap_row):
        orig = _map_encoded_to_original(enc_name)
        if orig in aggregated:
            aggregated[orig] += float(val)

    contributions = []
    for feat, s_val in aggregated.items():
        contributions.append(
            {
                "feature": feat,
                "label": FEATURE_DISPLAY_NAMES.get(feat, feat),
                "value": cleaned[feat],
                "shap_value": round(s_val, 4),
                "direction": "Tăng nguy cơ" if s_val >= 0 else "Giảm nguy cơ",
            }
        )

    contributions.sort(key=lambda item: abs(item["shap_value"]), reverse=True)
    base_val = float(np.asarray(explainer.expected_value).ravel()[0])

    return {
        "base_value": round(base_val, 4),
        "contributions": contributions,
        "note": (
            "SHAP giải thích mức độ đóng góp của từng đặc trưng vào đầu ra của mô hình, "
            "không chứng minh quan hệ nhân quả y khoa."
        ),
    }
