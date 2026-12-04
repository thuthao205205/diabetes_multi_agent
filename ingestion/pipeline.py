from pathlib import Path
from typing import Any

from config.config import CHUNK_OVERLAP, CHUNK_SIZE, PROCESSED_DIR, SOURCES_FILE
from ingestion.chunking import chunk_document
from ingestion.pdf_loader import load_pdf_source
from ingestion.text_cleaner import clean_text
from ingestion.web_loader import load_web_source
from utils.helpers import load_json, save_json
from utils.logger import get_logger

logger = get_logger(__name__)


def _normalize_document(doc: dict[str, Any]) -> dict[str, Any]:
    """Clean text fields in a loaded document while preserving metadata."""
    normalized = dict(doc)
    normalized["text"] = clean_text(doc.get("text", ""))
    if "pages" in doc and doc["pages"]:
        normalized["pages"] = [
            {"page_number": p["page_number"], "text": clean_text(p.get("text", ""))}
            for p in doc["pages"]
            if clean_text(p.get("text", ""))
        ]
    return normalized


def run_ingestion_pipeline(
    sources_path: Path = SOURCES_FILE,
    output_dir: Path = PROCESSED_DIR,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> dict[str, Any]:
    """Load all web and PDF sources, clean, chunk, and save processed JSON files."""
    sources_cfg = load_json(sources_path)
    web_sources: list[str] = sources_cfg.get("web_sources", [])
    pdf_sources: list[str] = sources_cfg.get("pdf_sources", [])

    documents: list[dict[str, Any]] = []
    all_chunks: list[dict[str, Any]] = []

    for idx, url in enumerate(web_sources, start=1):
        source_id = f"source_{idx:02d}"
        raw_doc = load_web_source(url, source_id=source_id)
        doc = _normalize_document(raw_doc)
        documents.append(doc)
        all_chunks.extend(chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap))

    for idx, pdf_path in enumerate(pdf_sources, start=1):
        source_id = f"pdf_{idx:02d}"
        raw_doc = load_pdf_source(pdf_path, source_id=source_id)
        doc = _normalize_document(raw_doc)
        documents.append(doc)
        all_chunks.extend(chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap))

    docs_out = output_dir / "documents.json"
    chunks_out = output_dir / "chunks.json"
    save_json(documents, docs_out)
    save_json(all_chunks, chunks_out)

    summary = {
        "total_sources": len(documents),
        "successful_sources": sum(1 for d in documents if d.get("status") == "success"),
        "failed_sources": [
            {"source_id": d["source_id"], "status": d["status"]}
            for d in documents
            if d.get("status") != "success"
        ],
        "total_chunks": len(all_chunks),
        "documents_path": str(docs_out),
        "chunks_path": str(chunks_out),
    }
    logger.info(
        "Ingestion complete: %d/%d sources succeeded, %d chunks generated.",
        summary["successful_sources"],
        summary["total_sources"],
        summary["total_chunks"],
    )
    return summary


if __name__ == "__main__":
    result = run_ingestion_pipeline()
    print(result)
