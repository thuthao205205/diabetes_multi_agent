import re
from pathlib import Path
from typing import Any

import numpy as np
from google import genai
from google.genai import types
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from agents.prompts import RAG_SYSTEM_PROMPT
from config.config import GEMINI_API_KEY, GEMINI_MODEL, PROCESSED_DIR
from knowledge_graph.graph_queries import query_graph_for_keywords
from utils.helpers import load_json
from utils.logger import get_logger

logger = get_logger(__name__)

VIETNAMESE_STOPWORDS = {
    "là", "và", "của", "cho", "với", "như", "thế", "nào", "gì", "có", "không",
    "được", "trong", "khi", "này", "đó", "các", "những", "một", "về", "tại",
    "bị", "do", "để", "hay", "hoặc", "nhưng", "nếu", "thì", "vì", "tôi", "bạn",
}


class RAGAgent:
    """Hybrid RAG Agent combining TF-IDF chunk retrieval and Neo4j Knowledge Graph facts."""

    def __init__(self, chunks_path: Path = PROCESSED_DIR / "chunks.json") -> None:
        self.chunks_path = chunks_path
        self.chunks: list[dict[str, Any]] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix: Any = None
        self._load_index()

    def _load_index(self) -> None:
        if not self.chunks_path.exists():
            logger.warning("Chunks file not found at %s", self.chunks_path)
            return
        self.chunks = load_json(self.chunks_path)
        texts = [c.get("text", "") for c in self.chunks]
        if texts:
            self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=15000)
            self._tfidf_matrix = self._vectorizer.fit_transform(texts)
            logger.info("Loaded RAG index with %d chunks.", len(self.chunks))

    @staticmethod
    def _extract_keywords(query: str) -> list[str]:
        tokens = re.findall(r"[\w]+", query.lower())
        return [t for t in tokens if len(t) >= 2 and t not in VIETNAMESE_STOPWORDS]

    def retrieve_chunks(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Retrieve top-k most relevant chunks using TF-IDF cosine similarity."""
        if not self.chunks or self._vectorizer is None or self._tfidf_matrix is None:
            return []

        q_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self._tfidf_matrix).ravel()
        top_indices = np.argsort(scores)[::-1][:top_k]

        results: list[dict[str, Any]] = []
        for idx in top_indices:
            score = float(scores[idx])
            if score <= 0.01:
                continue
            chunk = dict(self.chunks[int(idx)])
            chunk["score"] = round(score, 4)
            results.append(chunk)
        return results

    def retrieve_graph_facts(self, query: str, limit: int = 12) -> list[dict[str, Any]]:
        """Query Neo4j Knowledge Graph for entities and relationships matching query keywords."""
        keywords = self._extract_keywords(query)
        if not keywords:
            return []
        return query_graph_for_keywords(keywords, limit=limit)

    @staticmethod
    def _collect_sources(
        chunks: list[dict[str, Any]],
        graph_facts: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        seen: dict[str, dict[str, Any]] = {}
        for c in chunks:
            sid = c.get("source_id", "")
            if sid and sid not in seen:
                seen[sid] = {
                    "source_id": sid,
                    "source_type": c.get("source_type"),
                    "title": c.get("title"),
                    "url": c.get("source_url"),
                    "file_name": c.get("file_name"),
                    "pages": [],
                }
            if sid and c.get("page_number") is not None:
                if c["page_number"] not in seen[sid]["pages"]:
                    seen[sid]["pages"].append(c["page_number"])

        for fact in graph_facts:
            for src in fact.get("sources", []):
                sid = src.get("source_id")
                if sid and sid not in seen:
                    seen[sid] = {
                        "source_id": sid,
                        "source_type": src.get("source_type"),
                        "title": src.get("title"),
                        "url": src.get("url"),
                        "file_name": src.get("file_name"),
                        "pages": [],
                    }
        return list(seen.values())

    def answer_question(self, query: str, top_k: int = 5) -> dict[str, Any]:
        """Retrieve context from chunks & Neo4j, then generate a grounded answer via Gemini."""
        chunks = self.retrieve_chunks(query, top_k=top_k)
        graph_facts = self.retrieve_graph_facts(query)
        sources = self._collect_sources(chunks, graph_facts)

        if not chunks and not graph_facts:
            return {
                "answer": (
                    "Xin lỗi, tôi không tìm thấy đủ bằng chứng trong các tài liệu và Knowledge Graph "
                    "đã nạp để trả lời câu hỏi này. Bạn vui lòng tham khảo thêm ý kiến bác sĩ hoặc "
                    "bổ sung nguồn tài liệu liên quan."
                ),
                "sources": [],
                "retrieved_chunks": [],
                "graph_facts": [],
                "insufficient_evidence": True,
            }

        context_parts: list[str] = []
        if chunks:
            context_parts.append("=== ĐOẠN TRÍCH TÀI LIỆU ===")
            for c in chunks:
                page_info = f", trang {c['page_number']}" if c.get("page_number") else ""
                context_parts.append(
                    f"[{c['chunk_id']} | Nguồn: {c.get('title')} ({c.get('source_id')}{page_info})]\n{c['text']}"
                )

        if graph_facts:
            context_parts.append("\n=== THÔNG TIN TỪ KNOWLEDGE GRAPH ===")
            for f in graph_facts:
                if f.get("relation") and f.get("related_name"):
                    context_parts.append(
                        f"- ({f.get('entity_label')}: {f.get('entity_name')}) "
                        f"-[{f.get('relation')}]-> "
                        f"({f.get('related_label')}: {f.get('related_name')})"
                    )
                else:
                    context_parts.append(
                        f"- {f.get('entity_label')}: {f.get('entity_name')} — {f.get('description', '')}"
                    )

        prompt = (
            f"Câu hỏi của người dùng: {query}\n\n"
            f"Ngữ cảnh truy xuất được:\n{chr(10).join(context_parts)}\n\n"
            "Hãy trả lời câu hỏi dựa strictly trên ngữ cảnh trên và liệt kê nguồn tham khảo đã dùng."
        )

        if not GEMINI_API_KEY:
            return {
                "answer": "Thiếu GEMINI_API_KEY trong cấu hình nên chưa thể tổng hợp câu trả lời bằng LLM.",
                "sources": sources,
                "retrieved_chunks": [c["chunk_id"] for c in chunks],
                "graph_facts": graph_facts,
                "insufficient_evidence": False,
            }

        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=RAG_SYSTEM_PROMPT,
                temperature=0.2,
            ),
        )

        return {
            "answer": (response.text or "").strip(),
            "sources": sources,
            "retrieved_chunks": [c["chunk_id"] for c in chunks],
            "graph_facts": graph_facts,
            "insufficient_evidence": False,
        }
