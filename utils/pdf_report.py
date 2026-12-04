from pathlib import Path
from typing import Any

from fpdf import FPDF

from utils.helpers import utc_now_iso

UNICODE_FONT_CANDIDATES = [
    Path(r"C:\Windows\Fonts\arial.ttf"),
    Path(r"C:\Windows\Fonts\tahoma.ttf"),
    Path(r"C:\Windows\Fonts\segoeui.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
]

UNICODE_BOLD_CANDIDATES = [
    Path(r"C:\Windows\Fonts\arialbd.ttf"),
    Path(r"C:\Windows\Fonts\tahomabd.ttf"),
    Path(r"C:\Windows\Fonts\segoeuib.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
]


def _find_font(candidates: list[Path]) -> Path | None:
    for path in candidates:
        try:
            if path.exists():
                return path
        except OSError:
            continue
    return None


def _write_line(pdf: FPDF, text: str, h: float = 6) -> None:
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(pdf.epw, h, text, new_x="LMARGIN", new_y="NEXT")


def generate_prediction_pdf(
    input_data: dict[str, Any],
    prediction_result: dict[str, Any],
    lifestyle_result: dict[str, Any] | None = None,
    display_name: str = "Người dùng",
    created_at: str | None = None,
) -> bytes:
    """Generate a Vietnamese Unicode PDF summary report for a diabetes risk prediction."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    regular_font = _find_font(UNICODE_FONT_CANDIDATES)
    bold_font = _find_font(UNICODE_BOLD_CANDIDATES)

    if regular_font:
        pdf.add_font("UniFont", "", str(regular_font))
        if bold_font:
            pdf.add_font("UniFont", "B", str(bold_font))
        else:
            pdf.add_font("UniFont", "B", str(regular_font))
        font_family = "UniFont"
    else:
        font_family = "Helvetica"

    pdf.set_font(font_family, "B", 15)
    pdf.cell(0, 10, "BÁO CÁO ƯỚC TÍNH NGUY CƠ TIỂU ĐƯỜNG", new_x="LMARGIN", new_y="NEXT", align="C")

    pdf.set_font(font_family, "", 10)
    pdf.cell(
        0,
        7,
        f"Người dùng: {display_name} | Thời gian: {created_at or utc_now_iso()}",
        new_x="LMARGIN",
        new_y="NEXT",
        align="C",
    )
    pdf.ln(4)

    # Section 1: Input metrics
    pdf.set_font(font_family, "B", 12)
    pdf.cell(0, 8, "1. Chỉ số sức khỏe đầu vào", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(font_family, "", 10)
    metric_lines = [
        f"- Giới tính: {input_data.get('gender')} | Tuổi: {input_data.get('age')} năm",
        f"- BMI: {input_data.get('bmi')} kg/m² | HbA1c: {input_data.get('HbA1c_level')}% | Đường huyết: {input_data.get('blood_glucose_level')} mg/dL",
        f"- Tăng huyết áp: {'Có' if input_data.get('hypertension') == 1 else 'Không'} | Bệnh tim: {'Có' if input_data.get('heart_disease') == 1 else 'Không'} | Hút thuốc: {input_data.get('smoking_history')}",
    ]
    for line in metric_lines:
        _write_line(pdf, line)
    pdf.ln(3)

    # Section 2: Prediction result
    pdf.set_font(font_family, "B", 12)
    pdf.cell(0, 8, "2. Kết quả từ mô hình Deep Learning", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(font_family, "", 10)
    prob = prediction_result.get("probability")
    prob_str = f"{prob * 100:.2f}%" if isinstance(prob, (int, float)) else "N/A"
    _write_line(
        pdf,
        f"- Phân loại: {prediction_result.get('risk_label') or prediction_result.get('prediction')}\n"
        f"- Xác suất dự đoán: {prob_str} (Ngưỡng: {prediction_result.get('threshold')}, Phiên bản: {prediction_result.get('model_version')})",
    )
    pdf.ln(3)

    # Section 3: SHAP contributions
    explanation = prediction_result.get("explanation") or {}
    contributions = explanation.get("contributions") or []
    if contributions:
        pdf.set_font(font_family, "B", 12)
        pdf.cell(0, 8, "3. Mức độ đóng góp của đặc trưng (SHAP)", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font(font_family, "", 10)
        for c in contributions[:5]:
            _write_line(
                pdf,
                f"- {c['label']} ({c['value']}): {c['shap_value']:+.4f} ({c['direction']})",
            )
        pdf.ln(3)

    # Section 4: Lifestyle recommendations
    if lifestyle_result and lifestyle_result.get("status") == "success":
        pdf.set_font(font_family, "B", 12)
        pdf.cell(0, 8, "4. Khuyến nghị lối sống tham khảo", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font(font_family, "", 10)
        if lifestyle_result.get("summary"):
            _write_line(pdf, f"- {lifestyle_result['summary']}")
        recs = lifestyle_result.get("recommendations") or {}
        for key in ("physical_activity", "nutrition", "habits_and_monitoring"):
            for item in recs.get(key, [])[:2]:
                _write_line(pdf, f"- {item}")
        pdf.ln(3)

    # Disclaimer
    pdf.set_font(font_family, "B", 11)
    pdf.cell(0, 8, "Miễn trừ trách nhiệm", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(font_family, "", 9)
    _write_line(
        pdf,
        "Báo cáo này chỉ mang tính hỗ trợ tra cứu thông tin và ước tính nguy cơ tham khảo, "
        "không thay thế chẩn đoán lâm sàng, xét nghiệm chuyên sâu hoặc tư vấn trực tiếp của bác sĩ.",
        h=5,
    )

    return bytes(pdf.output())
