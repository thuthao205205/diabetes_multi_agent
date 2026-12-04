from utils.pdf_report import generate_prediction_pdf


def test_generate_prediction_pdf_returns_valid_pdf_bytes():
    input_data = {
        "gender": "Female",
        "age": 55,
        "hypertension": 1,
        "heart_disease": 0,
        "smoking_history": "never",
        "bmi": 28.5,
        "HbA1c_level": 7.1,
        "blood_glucose_level": 185,
    }
    pred_result = {
        "prediction": 1,
        "probability": 0.92,
        "threshold": 0.8,
        "model_version": "v1",
        "risk_label": "Nguy cơ cao (theo ngưỡng mô hình)",
        "explanation": {
            "contributions": [
                {"label": "HbA1c (%)", "value": 7.1, "shap_value": 0.35, "direction": "Tăng nguy cơ"},
            ]
        },
    }
    lifestyle_result = {
        "status": "success",
        "summary": "Phát hiện 2 yếu tố cần lưu ý.",
        "recommendations": {
            "physical_activity": ["Đi bộ nhanh 150 phút/tuần."],
            "nutrition": ["Giảm tinh bột tinh chế."],
            "habits_and_monitoring": ["Theo dõi đường huyết định kỳ."],
        },
    }

    pdf_bytes = generate_prediction_pdf(
        input_data=input_data,
        prediction_result=pred_result,
        lifestyle_result=lifestyle_result,
        display_name="Nguyễn Văn A",
    )
    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1000
