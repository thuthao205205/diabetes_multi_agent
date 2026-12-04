from typing import Any

from agents.rag_agent import RAGAgent
from utils.health_profile import HealthProfile
from utils.logger import get_logger

logger = get_logger(__name__)


class LifestyleAgent:
    """Rule-based Lifestyle Analysis Agent backed by ingested medical references."""

    def __init__(self, rag_agent: RAGAgent | None = None) -> None:
        self.rag_agent = rag_agent

    def analyze(self, profile: HealthProfile | dict[str, Any]) -> dict[str, Any]:
        """Analyze lifestyle and health metrics and return structured recommendations."""
        try:
            ctx = (
                profile.to_lifestyle_context()
                if isinstance(profile, HealthProfile)
                else dict(profile)
            )

            bmi = float(ctx.get("bmi", 22.0))
            age = float(ctx.get("age", 30.0))
            activity = str(ctx.get("activity_level", "moderate")).lower()
            smoking = str(ctx.get("smoking_history", "never")).lower()
            family_history = bool(ctx.get("family_history", False))
            hypertension = int(ctx.get("hypertension", 0))
            hba1c = float(ctx.get("HbA1c_level", 5.5))
            glucose = float(ctx.get("blood_glucose_level", 100))

            factors_to_watch: list[str] = []
            physical_recs: list[str] = []
            nutrition_recs: list[str] = []
            habit_recs: list[str] = []

            # 1. BMI evaluation (Asian-Pacific reference thresholds)
            if bmi >= 25.0:
                factors_to_watch.append(f"BMI cao ({bmi:.1f} kg/m² — nhóm béo phì theo ngưỡng châu Á)")
                nutrition_recs.append(
                    "Kiểm soát tổng năng lượng nạp vào, giảm tinh bột tinh chế và đồ uống có đường; ưu tiên rau xanh, ngũ cốc nguyên hạt và đạm nạc."
                )
            elif bmi >= 23.0:
                factors_to_watch.append(f"BMI ở mức thừa cân ({bmi:.1f} kg/m²)")
                nutrition_recs.append(
                    "Điều chỉnh khẩu phần hợp lý để đưa BMI về ngưỡng 18.5 – 22.9 kg/m², chia nhỏ bữa ăn trong ngày."
                )
            elif bmi < 18.5:
                factors_to_watch.append(f"BMI thấp ({bmi:.1f} kg/m² — thiếu cân)")
                nutrition_recs.append(
                    "Đảm bảo đủ dinh dưỡng cân đối (đạm, chất béo lành mạnh, tinh bột chậm) và theo dõi cân nặng."
                )
            else:
                nutrition_recs.append(
                    "Duy trì chế độ ăn cân bằng, giàu chất xơ, hạn chế đường đơn và chất béo bão hòa."
                )

            # 2. Physical activity
            if activity == "low":
                factors_to_watch.append("Mức độ vận động thể chất thấp (ít vận động)")
                physical_recs.append(
                    "Tăng dần thời gian vận động thể lực mức trung bình (đi bộ nhanh, đạp xe, bơi lội) đạt tối thiểu 150 phút/tuần, tránh ngồi liên tục quá lâu."
                )
            elif activity == "moderate":
                physical_recs.append(
                    "Duy trì thói quen vận động hiện tại (ít nhất 150 phút/tuần) và kết hợp thêm bài tập kháng lực nhẹ 2 buổi/tuần."
                )
            else:
                physical_recs.append(
                    "Tiếp tục duy trì cường độ vận động tích cực, chú ý theo dõi đường huyết trước/sau khi tập nếu có nguy cơ hạ đường huyết."
                )

            # 3. Smoking
            if smoking in {"current", "ever"}:
                factors_to_watch.append(f"Tiền sử hút thuốc ({smoking})")
                habit_recs.append(
                    "Hút thuốc làm tăng đề kháng insulin và nguy cơ biến chứng tim mạch; nên xây dựng kế hoạch giảm và bỏ thuốc lá."
                )

            # 4. Non-modifiable / monitoring factors
            if family_history:
                factors_to_watch.append("Có tiền sử gia đình mắc bệnh tiểu đường")
                habit_recs.append(
                    "Nên tầm soát đường huyết và HbA1c định kỳ dù chưa có triệu chứng rõ rệt."
                )
            if age >= 45:
                factors_to_watch.append(f"Độ tuổi {int(age)} (nhóm cần tầm soát định kỳ)")
            if hypertension == 1:
                factors_to_watch.append("Có tăng huyết áp")
                nutrition_recs.append("Hạn chế muối (< 5g/ngày) và theo dõi huyết áp thường xuyên.")
            if hba1c >= 5.7 or glucose >= 140:
                factors_to_watch.append(
                    f"Chỉ số đường huyết/HbA1c cần chú ý (HbA1c={hba1c}%, Glucose={int(glucose)} mg/dL)"
                )
                habit_recs.append(
                    "Trao đổi với bác sĩ chuyên khoa để được đánh giá lâm sàng và hướng dẫn theo dõi phù hợp."
                )

            if not habit_recs:
                habit_recs.append(
                    "Ngủ đủ giấc (7–8 giờ/đêm), quản lý căng thẳng và kiểm tra sức khỏe định kỳ."
                )

            # Retrieve supporting chunks without extra LLM cost
            supporting_sources: list[dict[str, Any]] = []
            if self.rag_agent is not None:
                chunks = self.rag_agent.retrieve_chunks(
                    "chế độ dinh dưỡng và luyện tập cho người bệnh tiểu đường", top_k=2
                )
                seen: set[str] = set()
                for c in chunks:
                    sid = c.get("source_id", "")
                    if sid and sid not in seen:
                        seen.add(sid)
                        supporting_sources.append(
                            {
                                "source_id": sid,
                                "title": c.get("title"),
                                "url": c.get("source_url"),
                                "file_name": c.get("file_name"),
                            }
                        )

            summary = (
                f"Phát hiện {len(factors_to_watch)} yếu tố lối sống/chỉ số cần lưu ý."
                if factors_to_watch
                else "Các yếu tố lối sống cơ bản đang ở mức thuận lợi; nên tiếp tục duy trì."
            )

            return {
                "status": "success",
                "summary": summary,
                "factors_to_watch": factors_to_watch,
                "recommendations": {
                    "physical_activity": physical_recs,
                    "nutrition": nutrition_recs,
                    "habits_and_monitoring": habit_recs,
                },
                "supporting_sources": supporting_sources,
                "limitations": [
                    "Gợi ý lối sống được tổng hợp theo quy tắc tham khảo chung, không thay thế phác đồ cá nhân hóa từ bác sĩ hoặc chuyên gia dinh dưỡng."
                ],
            }
        except Exception as exc:
            logger.error("LifestyleAgent error: %s", exc)
            return {
                "status": f"error: {exc}",
                "summary": "Không thể phân tích lối sống do lỗi dữ liệu.",
                "factors_to_watch": [],
                "recommendations": {},
                "supporting_sources": [],
                "limitations": [],
            }
