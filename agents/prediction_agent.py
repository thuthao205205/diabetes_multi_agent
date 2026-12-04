from typing import Any

from deep_learning.explain import explain_prediction_shap
from deep_learning.predict import predict_diabetes_risk
from utils.logger import get_logger

logger = get_logger(__name__)


class PredictionAgent:
    """Agent responsible for validating health metrics, predicting risk, and running SHAP."""

    def predict(
        self,
        patient_data: dict[str, Any],
        include_explanation: bool = True,
    ) -> dict[str, Any]:
        """Validate input and return diabetes risk prediction with optional SHAP explanation."""
        try:
            result = predict_diabetes_risk(patient_data)
            prob = result["probability"]
            if result["prediction"] == 1:
                risk_label = "Nguy cơ cao (theo ngưỡng mô hình)"
            elif prob >= 0.3:
                risk_label = "Nguy cơ trung bình / cần theo dõi"
            else:
                risk_label = "Nguy cơ thấp (theo ngưỡng mô hình)"

            result["risk_label"] = risk_label
            result["input_features"] = dict(patient_data)

            if include_explanation:
                try:
                    result["explanation"] = explain_prediction_shap(patient_data)
                except Exception as exp_exc:
                    logger.warning("SHAP explanation skipped due to error: %s", exp_exc)
                    result["explanation"] = None

            return result
        except Exception as exc:
            logger.error("PredictionAgent error: %s", exc)
            return {
                "prediction": None,
                "probability": None,
                "threshold": None,
                "model_version": None,
                "risk_label": None,
                "input_features": None,
                "explanation": None,
                "status": f"error: {exc}",
                "limitations": [
                    "Không thể thực hiện dự đoán do dữ liệu đầu vào không hợp lệ hoặc thiếu mô hình."
                ],
            }
