"""Plain UTF-8 text extractor."""

from __future__ import annotations

import re
from pathlib import Path

from app.core.config import Settings
from app.ingestion.models import ExtractedDocument, ExtractedSegment
from app.services.ingestion_service import PermanentIngestionError

EXTRACTOR_NAME = "utf8-text"
EXTRACTOR_VERSION = "1.0.0"

_PARA_SPLIT_RE = re.compile(r"\r?\n\s*\r?\n")


def extract_text(path: Path, settings: Settings) -> ExtractedDocument:
    """Decode UTF-8 text and split into paragraph segments."""
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise PermanentIngestionError("INVALID_UTF8", f"File is not valid UTF-8: {exc}") from exc

    if len(raw) > settings.max_extracted_text_chars:
        raise PermanentIngestionError(
            "EXTRACTED_TEXT_LIMIT_EXCEEDED",
            f"Extracted text exceeds limit of {settings.max_extracted_text_chars} chars",
        )

    segments = [
        ExtractedSegment(text=para.strip(), section_path=())
        for para in _PARA_SPLIT_RE.split(raw)
        if para.strip()
    ]
    return ExtractedDocument(
        segments=segments,
        extractor_name=EXTRACTOR_NAME,
        extractor_version=EXTRACTOR_VERSION,
        page_count=None,
    )
