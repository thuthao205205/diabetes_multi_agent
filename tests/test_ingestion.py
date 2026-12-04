from ingestion.chunking import chunk_document, split_text_with_overlap
from ingestion.text_cleaner import clean_text


def test_clean_text_normalizes_whitespace():
    raw = "  Đái   tháo đường \r\n\r\n\r\n  típ 2\t\t"
    cleaned = clean_text(raw)
    assert cleaned == "Đái tháo đường\n\ntíp 2"


def test_split_text_with_overlap_respects_size():
    text = " ".join(["tiểu đường"] * 200)
    chunks = split_text_with_overlap(text, chunk_size=200, chunk_overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 210 for c in chunks)


def test_chunk_document_preserves_metadata():
    doc = {
        "source_id": "source_01",
        "source_type": "website",
        "url": "https://example.org/test",
        "file_name": "source_01.txt",
        "title": "Bài viết mẫu",
        "author": "Vinmec",
        "published_date": None,
        "collected_at": "2026-12-03T00:00:00Z",
        "status": "success",
        "text": "Nội dung kiểm thử về triệu chứng khát nhiều và tiểu nhiều.",
    }
    chunks = chunk_document(doc, chunk_size=500, chunk_overlap=50)
    assert len(chunks) == 1
    assert chunks[0]["source_id"] == "source_01"
    assert chunks[0]["source_url"] == "https://example.org/test"
    assert chunks[0]["chunk_id"] == "source_01_chunk_0001"
