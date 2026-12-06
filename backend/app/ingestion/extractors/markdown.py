"""Markdown extractor preserving heading hierarchy in ``section_path``."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path

from markdown_it import MarkdownIt

from app.core.config import Settings
from app.ingestion.models import ExtractedDocument, ExtractedSegment
from app.services.ingestion_service import PermanentIngestionError

EXTRACTOR_NAME = "markdown-it-py"
EXTRACTOR_VERSION = importlib.metadata.version("markdown-it-py")


def _update_section_stack(stack: list[tuple[int, str]], level: int, heading: str) -> None:
    while stack and stack[-1][0] >= level:
        stack.pop()
    stack.append((level, heading))


def extract_markdown(path: Path, settings: Settings) -> ExtractedDocument:
    """Parse Markdown into ordered segments with heading ``section_path`` provenance."""
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise PermanentIngestionError("INVALID_UTF8", f"File is not valid UTF-8: {exc}") from exc

    if len(raw) > settings.max_extracted_text_chars:
        raise PermanentIngestionError(
            "EXTRACTED_TEXT_LIMIT_EXCEEDED",
            f"Extracted text exceeds limit of {settings.max_extracted_text_chars} chars",
        )

    md = MarkdownIt("commonmark")
    tokens = md.parse(raw)

    segments: list[ExtractedSegment] = []
    section_stack: list[tuple[int, str]] = []
    total_chars = 0

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.type == "heading_open":
            level = int(tok.tag[1]) if len(tok.tag) == 2 and tok.tag[1].isdigit() else 1
            heading_text = ""
            if i + 1 < len(tokens) and tokens[i + 1].type == "inline":
                heading_text = tokens[i + 1].content.strip()
            if heading_text:
                _update_section_stack(section_stack, level, heading_text)
                total_chars += len(heading_text)
                if total_chars > settings.max_extracted_text_chars:
                    raise PermanentIngestionError(
                        "EXTRACTED_TEXT_LIMIT_EXCEEDED",
                        f"Extracted text exceeds limit of "
                        f"{settings.max_extracted_text_chars} chars",
                    )
                segments.append(
                    ExtractedSegment(
                        text=heading_text,
                        section_path=tuple(h for _, h in section_stack),
                    )
                )
            i += 3
            continue

        if tok.type == "inline":
            text = tok.content.strip()
            if text:
                total_chars += len(text)
                if total_chars > settings.max_extracted_text_chars:
                    raise PermanentIngestionError(
                        "EXTRACTED_TEXT_LIMIT_EXCEEDED",
                        f"Extracted text exceeds limit of "
                        f"{settings.max_extracted_text_chars} chars",
                    )
                segments.append(
                    ExtractedSegment(
                        text=text,
                        section_path=tuple(h for _, h in section_stack),
                    )
                )
        elif tok.type in ("fence", "code_block"):
            code_text = tok.content.strip()
            if code_text:
                total_chars += len(code_text)
                if total_chars > settings.max_extracted_text_chars:
                    raise PermanentIngestionError(
                        "EXTRACTED_TEXT_LIMIT_EXCEEDED",
                        f"Extracted text exceeds limit of "
                        f"{settings.max_extracted_text_chars} chars",
                    )
                segments.append(
                    ExtractedSegment(
                        text=code_text,
                        section_path=tuple(h for _, h in section_stack),
                    )
                )
        i += 1

    return ExtractedDocument(
        segments=segments,
        extractor_name=EXTRACTOR_NAME,
        extractor_version=EXTRACTOR_VERSION,
        page_count=None,
    )
