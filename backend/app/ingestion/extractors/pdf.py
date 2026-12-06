"""PDF text extractor backed by pypdfium2 (Apache-2.0 / BSD-3-Clause)."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path

import pypdfium2 as pdfium  # type: ignore[import-untyped]
import pypdfium2.raw as pdfium_c  # type: ignore[import-untyped]

from app.core.config import Settings
from app.ingestion.models import ExtractedDocument, ExtractedSegment
from app.services.ingestion_service import PermanentIngestionError

EXTRACTOR_NAME = "pypdfium2"
EXTRACTOR_VERSION = importlib.metadata.version("pypdfium2")


def extract_pdf(path: Path, settings: Settings) -> ExtractedDocument:
    """Extract per-page text from a PDF with explicit resource cleanup and hard limits."""
    try:
        doc = pdfium.PdfDocument(str(path))
    except pdfium.PdfiumError as exc:
        err_code = getattr(exc, "err_code", None)
        msg_lower = str(exc).lower()
        if err_code == pdfium_c.FPDF_ERR_PASSWORD or "password" in msg_lower:
            raise PermanentIngestionError(
                "ENCRYPTED_PDF",
                "PDF is password-protected or encrypted and cannot be extracted",
            ) from exc
        raise PermanentIngestionError(
            "CORRUPT_PDF",
            f"PDF could not be opened or is corrupted: {exc}",
        ) from exc

    segments: list[ExtractedSegment] = []
    total_chars = 0
    try:
        page_count = len(doc)
        if page_count > settings.max_pdf_pages:
            raise PermanentIngestionError(
                "PAGE_LIMIT_EXCEEDED",
                f"PDF has {page_count} pages, exceeding limit of {settings.max_pdf_pages}",
            )

        for idx in range(page_count):
            page = doc[idx]
            textpage = None
            try:
                textpage = page.get_textpage()
                page_text = str(textpage.get_text_bounded())
            except pdfium.PdfiumError as exc:
                raise PermanentIngestionError(
                    "CORRUPT_PDF",
                    f"Failed extracting text from PDF page {idx + 1}: {exc}",
                ) from exc
            finally:
                if textpage is not None:
                    textpage.close()
                page.close()

            total_chars += len(page_text)
            if total_chars > settings.max_extracted_text_chars:
                raise PermanentIngestionError(
                    "EXTRACTED_TEXT_LIMIT_EXCEEDED",
                    f"Extracted text exceeds limit of {settings.max_extracted_text_chars} chars",
                )

            page_num = idx + 1
            segments.append(
                ExtractedSegment(
                    text=page_text,
                    page_start=page_num,
                    page_end=page_num,
                    section_path=(),
                )
            )
    finally:
        doc.close()

    return ExtractedDocument(
        segments=segments,
        extractor_name=EXTRACTOR_NAME,
        extractor_version=EXTRACTOR_VERSION,
        page_count=page_count,
    )
