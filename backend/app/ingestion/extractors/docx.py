"""DOCX extractor with zip-bomb guard and heading section_path provenance."""

from __future__ import annotations

import importlib.metadata
import re
import zipfile
from pathlib import Path

from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.core.config import Settings
from app.ingestion.models import ExtractedDocument, ExtractedSegment
from app.services.ingestion_service import PermanentIngestionError

EXTRACTOR_NAME = "python-docx"
EXTRACTOR_VERSION = importlib.metadata.version("python-docx")

_HEADING_STYLE_RE = re.compile(r"^Heading\s+([1-6])$", re.IGNORECASE)
_ZIP_READ_CHUNK = 65_536


def _check_docx_zip_limits(path: Path, max_uncompressed_bytes: int) -> None:
    """Guard against zip bombs by verifying both declared and actual decompressed size."""
    try:
        with zipfile.ZipFile(path, "r") as zf:
            declared_total = sum(info.file_size for info in zf.infolist())
            if declared_total > max_uncompressed_bytes:
                raise PermanentIngestionError(
                    "DOCX_UNCOMPRESSED_LIMIT_EXCEEDED",
                    f"DOCX uncompressed size ({declared_total} bytes) exceeds limit "
                    f"of {max_uncompressed_bytes} bytes",
                )

            # Stream-read actual decompressed bytes in case ZipInfo.file_size was spoofed.
            actual_total = 0
            for info in zf.infolist():
                with zf.open(info, "r") as member:
                    while True:
                        chunk = member.read(_ZIP_READ_CHUNK)
                        if not chunk:
                            break
                        actual_total += len(chunk)
                        if actual_total > max_uncompressed_bytes:
                            raise PermanentIngestionError(
                                "DOCX_UNCOMPRESSED_LIMIT_EXCEEDED",
                                f"DOCX decompressed size exceeds limit of "
                                f"{max_uncompressed_bytes} bytes",
                            )
    except PermanentIngestionError:
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile, RuntimeError, OSError) as exc:
        raise PermanentIngestionError(
            "CORRUPT_DOCX",
            f"DOCX archive is invalid or corrupted: {exc}",
        ) from exc


def _update_section_stack(stack: list[tuple[int, str]], level: int, heading: str) -> None:
    while stack and stack[-1][0] >= level:
        stack.pop()
    stack.append((level, heading))


def extract_docx(path: Path, settings: Settings) -> ExtractedDocument:
    """Extract paragraphs and tables from a DOCX in document order with ``section_path``."""
    _check_docx_zip_limits(path, settings.max_docx_uncompressed_bytes)

    try:
        doc = DocxDocument(str(path))
    except Exception as exc:
        raise PermanentIngestionError(
            "CORRUPT_DOCX",
            f"DOCX document could not be parsed: {exc}",
        ) from exc

    segments: list[ExtractedSegment] = []
    section_stack: list[tuple[int, str]] = []
    total_chars = 0

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                continue

            style_name = para.style.name if para.style and para.style.name else ""
            heading_match = _HEADING_STYLE_RE.match(style_name)
            if heading_match:
                level = int(heading_match.group(1))
                _update_section_stack(section_stack, level, text)
            elif style_name.lower() == "title":
                _update_section_stack(section_stack, 0, text)

            total_chars += len(text)
            if total_chars > settings.max_extracted_text_chars:
                raise PermanentIngestionError(
                    "EXTRACTED_TEXT_LIMIT_EXCEEDED",
                    f"Extracted text exceeds limit of {settings.max_extracted_text_chars} chars",
                )
            segments.append(
                ExtractedSegment(
                    text=text,
                    section_path=tuple(h for _, h in section_stack),
                )
            )
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            row_lines: list[str] = []
            for row in table.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(cells):
                    row_lines.append(" | ".join(cells))
            if not row_lines:
                continue
            table_text = "\n".join(row_lines)
            total_chars += len(table_text)
            if total_chars > settings.max_extracted_text_chars:
                raise PermanentIngestionError(
                    "EXTRACTED_TEXT_LIMIT_EXCEEDED",
                    f"Extracted text exceeds limit of {settings.max_extracted_text_chars} chars",
                )
            segments.append(
                ExtractedSegment(
                    text=table_text,
                    section_path=tuple(h for _, h in section_stack),
                )
            )

    return ExtractedDocument(
        segments=segments,
        extractor_name=EXTRACTOR_NAME,
        extractor_version=EXTRACTOR_VERSION,
        page_count=None,
    )
