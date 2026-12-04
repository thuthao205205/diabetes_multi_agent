from pathlib import Path
from typing import Any

from pypdf import PdfReader

from config.config import BASE_DIR
from utils.helpers import utc_now_iso
from utils.logger import get_logger

logger = get_logger(__name__)


def load_pdf_source(pdf_path: str | Path, source_id: str) -> dict[str, Any]:
    """Extract text page-by-page and metadata from a local PDF file."""
    collected_at = utc_now_iso()
    path = Path(pdf_path)
    if not path.is_absolute():
        path = BASE_DIR / path

    if not path.exists():
        logger.error("PDF file not found for %s: %s", source_id, path)
        return {
            "source_id": source_id,
            "source_type": "pdf",
            "url": None,
            "file_name": path.name,
            "title": path.stem,
            "author": None,
            "published_date": None,
            "collected_at": collected_at,
            "status": f"error: file not found ({path})",
            "pages": [],
            "text": "",
        }

    try:
        reader = PdfReader(str(path))
        meta = reader.metadata or {}
        title = str(meta.get("/Title") or path.stem).strip()
        author = str(meta.get("/Author")).strip() if meta.get("/Author") else None

        pages: list[dict[str, Any]] = []
        for idx, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages.append({"page_number": idx, "text": page_text})

        full_text = "\n\n".join(p["text"] for p in pages)
        logger.info("Loaded PDF %s (%d pages with text, %d chars)", source_id, len(pages), len(full_text))
        return {
            "source_id": source_id,
            "source_type": "pdf",
            "url": None,
            "file_name": path.name,
            "title": title,
            "author": author,
            "published_date": None,
            "collected_at": collected_at,
            "status": "success" if full_text.strip() else "empty",
            "total_pages": len(reader.pages),
            "pages": pages,
            "text": full_text,
        }
    except Exception as exc:
        logger.error("Failed to read PDF %s (%s): %s", source_id, path, exc)
        return {
            "source_id": source_id,
            "source_type": "pdf",
            "url": None,
            "file_name": path.name,
            "title": path.stem,
            "author": None,
            "published_date": None,
            "collected_at": collected_at,
            "status": f"error: {exc}",
            "pages": [],
            "text": "",
        }
