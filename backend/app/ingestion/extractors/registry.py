"""MIME-type extractor registry and combined extract + clean entry point."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from app.core.config import Settings
from app.ingestion.cleaner import clean_extracted_document
from app.ingestion.extractors.docx import extract_docx
from app.ingestion.extractors.html import extract_html
from app.ingestion.extractors.markdown import extract_markdown
from app.ingestion.extractors.pdf import extract_pdf
from app.ingestion.extractors.text import extract_text
from app.ingestion.models import CleanedDocument, ExtractedDocument
from app.services.ingestion_service import PermanentIngestionError

ExtractorFn = Callable[[Path, Settings], ExtractedDocument]

EXTRACTORS_BY_MIME: dict[str, ExtractorFn] = {
    "application/pdf": extract_pdf,
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": extract_docx,
    "text/plain": extract_text,
    "text/markdown": extract_markdown,
    "text/html": extract_html,
}


def extract_document(path: Path, mime_type: str, settings: Settings) -> ExtractedDocument:
    """Run the registered format extractor for ``mime_type``."""
    extractor = EXTRACTORS_BY_MIME.get(mime_type)
    if extractor is None:
        raise PermanentIngestionError(
            "UNSUPPORTED_MIME_TYPE",
            f"No extractor registered for MIME type '{mime_type}'",
        )
    return extractor(path, settings)


def extract_and_clean(path: Path, mime_type: str, settings: Settings) -> CleanedDocument:
    """Extract and clean a document, failing deterministically if no text remains."""
    extracted = extract_document(path, mime_type, settings)
    cleaned = clean_extracted_document(extracted)
    if not cleaned.canonical_text.strip():
        raise PermanentIngestionError(
            "NO_EXTRACTABLE_TEXT",
            "No extractable text found (scanned or image-only PDFs are not OCR'd in Phase 2)",
        )
    return cleaned
