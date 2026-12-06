"""HTML extractor using BeautifulSoup + lxml with script/style stripping."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path

from bs4 import BeautifulSoup, Tag

from app.core.config import Settings
from app.ingestion.models import ExtractedDocument, ExtractedSegment
from app.services.ingestion_service import PermanentIngestionError

EXTRACTOR_NAME = "beautifulsoup4+lxml"
EXTRACTOR_VERSION = (
    f"{importlib.metadata.version('beautifulsoup4')}+{importlib.metadata.version('lxml')}"
)

_STRIP_TAGS = ("script", "style", "noscript", "template", "iframe", "svg")
_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_BLOCK_TAGS = {"p", "li", "pre", "blockquote", "tr"}


def _update_section_stack(stack: list[tuple[int, str]], level: int, heading: str) -> None:
    while stack and stack[-1][0] >= level:
        stack.pop()
    stack.append((level, heading))


def extract_html(path: Path, settings: Settings) -> ExtractedDocument:
    """Strip unsafe/non-content tags and extract DOM blocks with ``section_path``."""
    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise PermanentIngestionError("INVALID_UTF8", f"File is not valid UTF-8: {exc}") from exc

    soup = BeautifulSoup(raw, "lxml")
    for tag in soup.find_all(list(_STRIP_TAGS)):
        tag.decompose()

    root: Tag = soup.body if soup.body is not None else soup

    segments: list[ExtractedSegment] = []
    section_stack: list[tuple[int, str]] = []
    total_chars = 0

    for node in root.find_all(list(_HEADING_TAGS | _BLOCK_TAGS)):
        if not isinstance(node, Tag):
            continue
        # Avoid duplicating text from nested block tags (e.g. <p> inside <li> or <blockquote>).
        if node.name in _BLOCK_TAGS and node.find_parent(list(_BLOCK_TAGS)) is not None:
            continue

        if node.name == "tr":
            cells = [
                c.get_text(" ", strip=True) for c in node.find_all(["th", "td"], recursive=False)
            ]
            text = " | ".join(c for c in cells if c)
        else:
            text = node.get_text(" ", strip=True)

        if not text:
            continue

        if node.name in _HEADING_TAGS:
            level = int(node.name[1])
            _update_section_stack(section_stack, level, text)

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

    # Fallback for minimal HTML without semantic block tags (e.g. <div>Hello</div>).
    if not segments:
        fallback = root.get_text("\n", strip=True)
        if fallback:
            if len(fallback) > settings.max_extracted_text_chars:
                raise PermanentIngestionError(
                    "EXTRACTED_TEXT_LIMIT_EXCEEDED",
                    f"Extracted text exceeds limit of {settings.max_extracted_text_chars} chars",
                )
            segments.append(ExtractedSegment(text=fallback, section_path=()))

    return ExtractedDocument(
        segments=segments,
        extractor_name=EXTRACTOR_NAME,
        extractor_version=EXTRACTOR_VERSION,
        page_count=None,
    )
