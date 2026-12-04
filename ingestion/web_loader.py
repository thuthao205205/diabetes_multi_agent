from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup

from config.config import RAW_URLS_DIR
from utils.helpers import utc_now_iso
from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    )
}


def _extract_meta(soup: BeautifulSoup, names: list[str]) -> str | None:
    for name in names:
        tag = soup.find("meta", attrs={"name": name}) or soup.find("meta", attrs={"property": name})
        if tag and tag.get("content"):
            return str(tag["content"]).strip()
    return None


def load_web_source(url: str, source_id: str, save_dir: Path = RAW_URLS_DIR) -> dict[str, Any]:
    """Fetch a web URL, extract its main text and metadata, and save raw text."""
    collected_at = utc_now_iso()
    try:
        response = requests.get(url, headers=DEFAULT_HEADERS, timeout=30)
        response.raise_for_status()
        response.encoding = response.apparent_encoding or "utf-8"

        soup = BeautifulSoup(response.text, "html.parser")
        title = ""
        if soup.title and soup.title.string:
            title = soup.title.string.strip()
        elif soup.find("h1"):
            title = soup.find("h1").get_text(strip=True)

        author = _extract_meta(soup, ["author", "article:author", "og:site_name"])
        published_date = _extract_meta(
            soup, ["article:published_time", "article:modified_time", "publish_date", "date"]
        )

        for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript", "form"]):
            tag.decompose()

        main_container = soup.find("article") or soup.find("main") or soup.body or soup
        blocks = [
            el.get_text(" ", strip=True)
            for el in main_container.find_all(["h1", "h2", "h3", "h4", "p", "li"])
        ]
        blocks = [b for b in blocks if b]
        raw_text = "\n\n".join(blocks) if blocks else main_container.get_text("\n", strip=True)

        save_dir.mkdir(parents=True, exist_ok=True)
        raw_file = save_dir / f"{source_id}.txt"
        raw_file.write_text(raw_text, encoding="utf-8")

        logger.info("Loaded web source %s (%d chars): %s", source_id, len(raw_text), url)
        return {
            "source_id": source_id,
            "source_type": "website",
            "url": url,
            "file_name": raw_file.name,
            "title": title or url,
            "author": author,
            "published_date": published_date,
            "collected_at": collected_at,
            "status": "success" if raw_text.strip() else "empty",
            "text": raw_text,
        }
    except Exception as exc:
        logger.error("Failed to load web source %s (%s): %s", source_id, url, exc)
        return {
            "source_id": source_id,
            "source_type": "website",
            "url": url,
            "file_name": None,
            "title": url,
            "author": None,
            "published_date": None,
            "collected_at": collected_at,
            "status": f"error: {exc}",
            "text": "",
        }
