from unittest.mock import MagicMock

from agents.coordinator_agent import CoordinatorAgent
from utils.health_profile import HealthProfile


def _make_mock_coordinator():
    mock_rag = MagicMock()
    mock_rag.answer_question.return_value = {
        "answer": "Thông tin y khoa có nguồn.",
        "sources": [{"source_id": "source_01"}],
        "retrieved_chunks": ["source_01_chunk_0001"],
        "graph_facts": [],
        "insufficient_evidence": False,
    }
    mock_pred = MagicMock()
    mock_pred.predict.return_value = {
        "prediction": 1,
        "probability": 0.91,
        "threshold": 0.8,
        "model_version": "v1",
        "status": "success",
        "limitations": ["Chỉ mang tính tham khảo."],
    }
    mock_lifestyle = MagicMock()
    mock_lifestyle.analyze.return_value = {
        "status": "success",
        "summary": "Cần tăng vận động.",
        "factors_to_watch": ["BMI cao"],
        "recommendations": {"physical_activity": ["Đi bộ 150 phút/tuần"]},
        "supporting_sources": [],
        "limitations": [],
    }
    coord = CoordinatorAgent(
        rag_agent=mock_rag,
        prediction_agent=mock_pred,
        lifestyle_agent=mock_lifestyle,
    )
    return coord, mock_rag, mock_pred, mock_lifestyle


def test_coordinator_routes_knowledge_qa():
    coord, mock_rag, mock_pred, mock_life = _make_mock_coordinator()
    resp = coord.handle_request(query="Triệu chứng bệnh tiểu đường là gì?")
    assert resp["intent"] == "knowledge_qa"
    assert resp["status"] == "success"
    assert resp["selected_agents"] == ["medical_knowledge"]
    mock_rag.answer_question.assert_called_once()
    mock_pred.predict.assert_not_called()
    mock_life.analyze.assert_not_called()


def test_coordinator_routes_lifestyle_with_profile():
    coord, mock_rag, mock_pred, mock_life = _make_mock_coordinator()
    profile = HealthProfile(age=45, bmi=26.0, activity_level="low")
    resp = coord.handle_request(query="Tư vấn lối sống và chế độ ăn cho tôi", health_profile=profile)
    assert resp["intent"] == "lifestyle"
    assert resp["selected_agents"] == ["lifestyle"]
    mock_life.analyze.assert_called_once()
    mock_pred.predict.assert_not_called()


def test_coordinator_routes_full_analysis_parallel():
    coord, mock_rag, mock_pred, mock_life = _make_mock_coordinator()
    profile = HealthProfile(age=55, bmi=28.0, HbA1c_level=7.0, blood_glucose_level=190)
    resp = coord.handle_request(query="Hãy phân tích tổng thể sức khỏe giúp tôi", health_profile=profile)
    assert resp["intent"] == "full_analysis"
    assert set(resp["selected_agents"]) == {"prediction", "lifestyle", "medical_knowledge"}
    assert resp["prediction_result"]["prediction"] == 1
    assert resp["lifestyle_result"]["status"] == "success"
    assert resp["rag_result"]["insufficient_evidence"] is False
    mock_pred.predict.assert_called_once()
    mock_life.analyze.assert_called_once()
    mock_rag.answer_question.assert_called_once()


def test_coordinator_handles_single_agent_failure_gracefully():
    coord, mock_rag, mock_pred, mock_life = _make_mock_coordinator()
    mock_rag.answer_question.side_effect = RuntimeError("API rate limit")
    profile = HealthProfile(age=55, bmi=28.0)

    resp = coord.handle_request(query="Phân tích tổng thể", health_profile=profile)
    assert resp["status"] == "success"
    assert resp["agent_statuses"]["prediction"] == "success"
    assert resp["agent_statuses"]["lifestyle"] == "success"
    assert resp["agent_statuses"]["medical_knowledge"].startswith("error:")
