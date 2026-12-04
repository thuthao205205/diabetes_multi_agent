from typing import Any

from config.config import CHUNK_OVERLAP, CHUNK_SIZE


def split_text_with_overlap(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph or sentence boundaries."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking on paragraph, newline, or sentence end near the window end
            window = text[start:end]
            split_pos = max(
                window.rfind("\n\n"),
                window.rfind(". "),
                window.rfind("? "),
                window.rfind("! "),
                window.rfind("\n"),
                window.rfind(" "),
            )
            if split_pos > chunk_size // 3:
                end = start + split_pos + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def chunk_document(
    document: dict[str, Any],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Convert a normalized document into metadata-preserving chunks."""
    if document.get("status") != "success":
        return []

    source_id = document["source_id"]
    base_meta = {
        "source_id": source_id,
        "source_type": document.get("source_type"),
        "source_url": document.get("url"),
        "file_name": document.get("file_name"),
        "title": document.get("title"),
        "author": document.get("author"),
        "published_date": document.get("published_date"),
        "collected_at": document.get("collected_at"),
    }

    chunks: list[dict[str, Any]] = []
    chunk_counter = 1

    pages = document.get("pages")
    if pages:
        for page in pages:
            page_num = page.get("page_number")
            for piece in split_text_with_overlap(page.get("text", ""), chunk_size, chunk_overlap):
                chunks.append(
                    {
                        "chunk_id": f"{source_id}_chunk_{chunk_counter:04d}",
                        "chunk_index": chunk_counter,
                        "page_number": page_num,
                        "text": piece,
                        **base_meta,
                    }
                )
                chunk_counter += 1
    else:
        for piece in split_text_with_overlap(document.get("text", ""), chunk_size, chunk_overlap):
            chunks.append(
                {
                    "chunk_id": f"{source_id}_chunk_{chunk_counter:04d}",
                    "chunk_index": chunk_counter,
                    "page_number": None,
                    "text": piece,
                    **base_meta,
                }
            )
            chunk_counter += 1

    return chunks
