import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from agents.lifestyle_agent import LifestyleAgent
from agents.prediction_agent import PredictionAgent
from agents.rag_agent import RAGAgent
from utils.health_profile import HealthProfile
from utils.logger import get_logger

logger = get_logger(__name__)

PREDICTION_KEYWORDS = (
    "dự đoán", "ước tính nguy cơ", "nguy cơ mắc", "tính nguy cơ",
    "chỉ số của tôi", "kết quả xét nghiệm của tôi", "nguy cơ của tôi",
)

LIFESTYLE_KEYWORDS = (
    "lối sống", "vận động", "tập thể dục", "tập luyện", "chế độ ăn",
    "dinh dưỡng", "thói quen", "sinh hoạt", "cải thiện sức khỏe", "giảm cân",
)

FULL_ANALYSIS_KEYWORDS = (
    "phân tích tổng thể", "tổng quan sức khỏe", "đánh giá toàn diện",
    "tư vấn toàn diện", "phân tích toàn bộ",
)


class CoordinatorAgent:
    """Central Coordinator routing requests across Prediction, Lifestyle, and RAG Agents."""

    def __init__(
        self,
        rag_agent: RAGAgent | None = None,
        prediction_agent: PredictionAgent | None = None,
        lifestyle_agent: LifestyleAgent | None = None,
    ) -> None:
        self.rag_agent = rag_agent or RAGAgent()
        self.prediction_agent = prediction_agent or PredictionAgent()
        self.lifestyle_agent = lifestyle_agent or LifestyleAgent(rag_agent=self.rag_agent)

    @staticmethod
    def classify_intent(
        query: str | None,
        has_health_data: bool,
        force_intent: str | None = None,
    ) -> str:
        """Classify request into one of the Multi-Agent routing intents."""
        if force_intent:
            return force_intent

        has_query = bool(query and query.strip())
        if not has_query and not has_health_data:
            return "empty"

        q_lower = (query or "").lower()

        if has_query:
            if any(kw in q_lower for kw in FULL_ANALYSIS_KEYWORDS):
                return "full_analysis" if has_health_data else "risk_prediction_missing_data"
            if any(kw in q_lower for kw in LIFESTYLE_KEYWORDS):
                return "lifestyle" if has_health_data else "knowledge_qa"
            if any(kw in q_lower for kw in PREDICTION_KEYWORDS):
                return "explain_prediction" if has_health_data else "risk_prediction_missing_data"
            if has_health_data:
                # Health data + general medical question (e.g. "Giải thích chỉ số HbA1c giúp tôi")
                return "explain_prediction"
            return "knowledge_qa"

        # Only health data provided without a text query -> default to full_analysis
        return "risk_prediction"

    @staticmethod
    def _build_contextual_query(
        query: str | None,
        health_profile: HealthProfile | None,
        chat_history: list[dict[str, str]] | None = None,
    ) -> str:
        parts: list[str] = []
        if chat_history:
            recent = chat_history[-4:]
            history_lines = [
                f"{m.get('role', 'user')}: {m.get('content', '')}"
                for m in recent
                if m.get("content")
            ]
            if history_lines:
                parts.append("Ngữ cảnh hội thoại gần đây:\n" + "\n".join(history_lines))

        if health_profile is not None:
            parts.append(
                f"Chỉ số hồ sơ sức khỏe hiện tại: Tuổi={health_profile.age}, "
                f"BMI={health_profile.bmi}, HbA1c={health_profile.HbA1c_level}%, "
                f"Glucose={health_profile.blood_glucose_level} mg/dL."
            )

        base_q = (query or "").strip() or "Chỉ số HbA1c, đường huyết, BMI và yếu tố nguy cơ bệnh tiểu đường"
        if parts:
            return f"{base_q}\n\n({'; '.join(parts)})"
        return base_q

    def _run_agent_timed(self, name: str, fn: Any, *args: Any, **kwargs: Any) -> tuple[str, Any, float, str]:
        t0 = time.perf_counter()
        try:
            res = fn(*args, **kwargs)
            elapsed = round((time.perf_counter() - t0) * 1000, 2)
            status = res.get("status", "success") if isinstance(res, dict) else "success"
            return name, res, elapsed, str(status)
        except Exception as exc:
            elapsed = round((time.perf_counter() - t0) * 1000, 2)
            logger.error("Agent %s failed: %s", name, exc)
            return name, {"status": f"error: {exc}"}, elapsed, f"error: {exc}"

    def handle_request(
        self,
        query: str | None = None,
        patient_data: dict[str, Any] | None = None,
        health_profile: HealthProfile | None = None,
        chat_history: list[dict[str, str]] | None = None,
        include_rag_explanation: bool = True,
        force_intent: str | None = None,
    ) -> dict[str, Any]:
        """Route request to selected agents (in parallel when independent) and aggregate results."""
        effective_profile = health_profile
        model_features = (
            effective_profile.to_model_features()
            if effective_profile is not None
            else patient_data
        )
        lifestyle_input = (
            effective_profile
            if effective_profile is not None
            else patient_data
        )
        has_health_data = bool(model_features)

        intent = self.classify_intent(query, has_health_data, force_intent=force_intent)

        if intent == "empty":
            return {
                "intent": intent,
                "status": "error",
                "selected_agents": [],
                "agent_statuses": {},
                "timings_ms": {},
                "message": "Vui lòng nhập câu hỏi hoặc thông tin chỉ số sức khỏe.",
            }

        if intent == "risk_prediction_missing_data":
            return {
                "intent": intent,
                "status": "needs_input",
                "selected_agents": [],
                "agent_statuses": {},
                "timings_ms": {},
                "message": (
                    "Để ước tính nguy cơ tiểu đường, vui lòng cập nhật đầy đủ các chỉ số "
                    "trong Hồ sơ sức khỏe (Health Profile) hoặc biểu mẫu Ước tính nguy cơ."
                ),
            }

        tasks: dict[str, tuple[Any, tuple[Any, ...], dict[str, Any]]] = {}

        if intent == "knowledge_qa":
            rag_query = self._build_contextual_query(query, effective_profile, chat_history)
            tasks["medical_knowledge"] = (self.rag_agent.answer_question, (rag_query,), {"top_k": 5})

        elif intent == "risk_prediction":
            tasks["prediction"] = (self.prediction_agent.predict, (model_features,), {})
            if include_rag_explanation:
                rag_query = self._build_contextual_query(query, effective_profile, chat_history)
                tasks["medical_knowledge"] = (self.rag_agent.answer_question, (rag_query,), {"top_k": 3})

        elif intent == "lifestyle":
            tasks["lifestyle"] = (self.lifestyle_agent.analyze, (lifestyle_input,), {})

        elif intent == "explain_prediction":
            tasks["prediction"] = (self.prediction_agent.predict, (model_features,), {})
            rag_query = self._build_contextual_query(query, effective_profile, chat_history)
            tasks["medical_knowledge"] = (self.rag_agent.answer_question, (rag_query,), {"top_k": 4})

        elif intent == "full_analysis":
            tasks["prediction"] = (self.prediction_agent.predict, (model_features,), {})
            tasks["lifestyle"] = (self.lifestyle_agent.analyze, (lifestyle_input,), {})
            rag_query = self._build_contextual_query(query, effective_profile, chat_history)
            tasks["medical_knowledge"] = (self.rag_agent.answer_question, (rag_query,), {"top_k": 4})

        selected_agents = list(tasks.keys())
        results: dict[str, Any] = {}
        agent_statuses: dict[str, str] = {}
        timings_ms: dict[str, float] = {}

        if len(tasks) == 1:
            name, (fn, args, kwargs) = next(iter(tasks.items()))
            _, res, elapsed, status = self._run_agent_timed(name, fn, *args, **kwargs)
            results[name] = res
            agent_statuses[name] = status
            timings_ms[name] = elapsed
        else:
            with ThreadPoolExecutor(max_workers=len(tasks)) as executor:
                futures = [
                    executor.submit(self._run_agent_timed, name, fn, *args, **kwargs)
                    for name, (fn, args, kwargs) in tasks.items()
                ]
                for fut in as_completed(futures):
                    name, res, elapsed, status = fut.result()
                    results[name] = res
                    agent_statuses[name] = status
                    timings_ms[name] = elapsed

        pred_res = results.get("prediction")
        lifestyle_res = results.get("lifestyle")
        rag_res = results.get("medical_knowledge")

        # Overall status is success if at least one selected agent succeeded
        any_success = any(
            not st.startswith("error") for st in agent_statuses.values()
        )

        return {
            "intent": intent,
            "status": "success" if any_success else "error",
            "selected_agents": selected_agents,
            "agent_statuses": agent_statuses,
            "timings_ms": timings_ms,
            "prediction_result": pred_res,
            "lifestyle_result": lifestyle_res,
            "rag_result": rag_res,
            "disclaimer": (
                "Kết quả phân tích và ước tính chỉ mang tính hỗ trợ tham khảo, "
                "không thay thế chẩn đoán lâm sàng hoặc phác đồ điều trị của bác sĩ."
            ),
        }
