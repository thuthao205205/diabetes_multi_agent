from unittest.mock import patch

from agents.rag_agent import RAGAgent


def test_rag_agent_insufficient_evidence():
    agent = RAGAgent()
    with patch.object(agent, "retrieve_chunks", return_value=[]), patch.object(
        agent, "retrieve_graph_facts", return_value=[]
    ):
        res = agent.answer_question("Câu hỏi không có trong tài liệu xyz123")
        assert res["insufficient_evidence"] is True
        assert res["sources"] == []
