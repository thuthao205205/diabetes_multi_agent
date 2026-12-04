import json
import time
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from config.config import GEMINI_API_KEY, GEMINI_MODEL, PROCESSED_DIR
from utils.helpers import load_json, save_json
from utils.logger import get_logger

logger = get_logger(__name__)

VALID_LABELS = {"Disease", "Symptom", "RiskFactor", "Test", "Treatment"}
VALID_REL_TYPES = {"HAS_SYMPTOM", "HAS_RISK_FACTOR", "ASSESSED_BY", "TREATED_BY"}

EXTRACTION_SYSTEM_PROMPT = """Bạn là hệ thống trích xuất tri thức y khoa về bệnh tiểu đường (đái tháo đường).
Từ các đoạn văn bản (chunks) được cung cấp, hãy trích xuất các thực thể và quan hệ CÓ CĂN CỨ RÕ RÀNG trong văn bản.

Chỉ sử dụng các nhãn thực thể (label) sau:
- Disease (ví dụ: Đái tháo đường típ 1, Đái tháo đường típ 2, Tiền đái tháo đường, Đái tháo đường thai kỳ)
- Symptom (triệu chứng: khát nhiều, tiểu nhiều, sụt cân, mờ mắt...)
- RiskFactor (yếu tố nguy cơ: thừa cân, béo phì, ít vận động, tiền sử gia đình...)
- Test (xét nghiệm/chẩn đoán: HbA1c, Glucose huyết tương lúc đói, Nghiệm pháp dung nạp glucose...)
- Treatment (điều trị/quản lý: Metformin, Insulin, chế độ ăn uống, tập luyện...)

Chỉ sử dụng các loại quan hệ (relation) sau:
- HAS_SYMPTOM (Disease -> Symptom)
- HAS_RISK_FACTOR (Disease -> RiskFactor)
- ASSESSED_BY (Disease -> Test)
- TREATED_BY (Disease -> Treatment)

Quy tắc bắt buộc:
1. Chuẩn hóa tên thực thể ngắn gọn, nhất quán bằng tiếng Việt.
2. Không suy đoán hoặc thêm kiến thức ngoài văn bản.
3. Mỗi thực thể và quan hệ phải gắn đúng `chunk_id` và `source_id` của đoạn văn chứa thông tin đó.
4. Trả về JSON hợp lệ theo schema:
{
  "entities": [
    {"name": "...", "label": "Disease|Symptom|RiskFactor|Test|Treatment", "description": "...", "chunk_id": "...", "source_id": "..."}
  ],
  "relationships": [
    {"source_name": "...", "source_label": "Disease", "relation": "HAS_SYMPTOM|HAS_RISK_FACTOR|ASSESSED_BY|TREATED_BY", "target_name": "...", "target_label": "...", "chunk_id": "...", "source_id": "..."}
  ]
}
"""


def _normalize_name(name: str) -> str:
    return " ".join(name.strip().split())


def _deduplicate_graph_data(
    raw_entities: list[dict[str, Any]],
    raw_relationships: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deduplicate entities and relationships while preserving provenance lists."""
    entity_map: dict[tuple[str, str], dict[str, Any]] = {}
    for ent in raw_entities:
        label = ent.get("label", "")
        name = _normalize_name(ent.get("name", ""))
        if label not in VALID_LABELS or not name:
            continue
        key = (label, name.lower())
        if key not in entity_map:
            entity_map[key] = {
                "name": name,
                "label": label,
                "description": ent.get("description", "").strip(),
                "source_ids": [],
                "chunk_ids": [],
            }
        src_id = ent.get("source_id")
        chk_id = ent.get("chunk_id")
        if src_id and src_id not in entity_map[key]["source_ids"]:
            entity_map[key]["source_ids"].append(src_id)
        if chk_id and chk_id not in entity_map[key]["chunk_ids"]:
            entity_map[key]["chunk_ids"].append(chk_id)

    rel_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    for rel in raw_relationships:
        rel_type = rel.get("relation", "")
        src_name = _normalize_name(rel.get("source_name", ""))
        tgt_name = _normalize_name(rel.get("target_name", ""))
        src_label = rel.get("source_label", "Disease")
        tgt_label = rel.get("target_label", "")
        if (
            rel_type not in VALID_REL_TYPES
            or not src_name
            or not tgt_name
            or src_label not in VALID_LABELS
            or tgt_label not in VALID_LABELS
        ):
            continue
        key = (src_name.lower(), rel_type, tgt_name.lower())
        if key not in rel_map:
            rel_map[key] = {
                "source_name": src_name,
                "source_label": src_label,
                "relation": rel_type,
                "target_name": tgt_name,
                "target_label": tgt_label,
                "source_ids": [],
                "chunk_ids": [],
            }
        src_id = rel.get("source_id")
        chk_id = rel.get("chunk_id")
        if src_id and src_id not in rel_map[key]["source_ids"]:
            rel_map[key]["source_ids"].append(src_id)
        if chk_id and chk_id not in rel_map[key]["chunk_ids"]:
            rel_map[key]["chunk_ids"].append(chk_id)

    return {
        "entities": list(entity_map.values()),
        "relationships": list(rel_map.values()),
    }


def extract_entities_from_chunks(
    chunks_path: Path = PROCESSED_DIR / "chunks.json",
    output_path: Path = PROCESSED_DIR / "graph_data.json",
    batch_size: int = 12,
    max_batches: int | None = None,
    sleep_seconds: float = 2.0,
) -> dict[str, Any]:
    """Extract entities and relationships from chunks using Gemini API in batches."""
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is not set in .env")

    chunks = load_json(chunks_path)
    client = genai.Client(api_key=GEMINI_API_KEY)

    raw_entities: list[dict[str, Any]] = []
    raw_relationships: list[dict[str, Any]] = []

    total_batches = (len(chunks) + batch_size - 1) // batch_size
    if max_batches is not None:
        total_batches = min(total_batches, max_batches)

    for batch_idx in range(total_batches):
        batch = chunks[batch_idx * batch_size : (batch_idx + 1) * batch_size]
        payload = [
            {
                "chunk_id": c["chunk_id"],
                "source_id": c["source_id"],
                "title": c.get("title", ""),
                "text": c["text"],
            }
            for c in batch
        ]
        user_prompt = (
            "Hãy trích xuất thực thể và quan hệ từ danh sách chunks JSON sau:\n"
            + json.dumps(payload, ensure_ascii=False)
        )

        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=EXTRACTION_SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            parsed = json.loads(response.text or "{}")
            raw_entities.extend(parsed.get("entities", []))
            raw_relationships.extend(parsed.get("relationships", []))
            logger.info(
                "Batch %d/%d extracted (%d entities, %d relationships so far)",
                batch_idx + 1,
                total_batches,
                len(raw_entities),
                len(raw_relationships),
            )
        except Exception as exc:
            logger.error("Error extracting batch %d/%d: %s", batch_idx + 1, total_batches, exc)

        if batch_idx + 1 < total_batches and sleep_seconds > 0:
            time.sleep(sleep_seconds)

    graph_data = _deduplicate_graph_data(raw_entities, raw_relationships)
    save_json(graph_data, output_path)
    logger.info(
        "Saved deduplicated graph data: %d entities, %d relationships -> %s",
        len(graph_data["entities"]),
        len(graph_data["relationships"]),
        output_path,
    )
    return graph_data


if __name__ == "__main__":
    extract_entities_from_chunks()
