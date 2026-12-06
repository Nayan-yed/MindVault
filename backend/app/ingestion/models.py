"""Structured extraction and cleaning models with page/section provenance."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ExtractedSegment:
    """One extracted logical block (page, paragraph, heading, or table text)."""

    text: str
    page_start: int | None = None
    page_end: int | None = None
    section_path: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExtractedDocument:
    """Raw extracted output before text cleaning."""

    segments: list[ExtractedSegment]
    extractor_name: str
    extractor_version: str
    page_count: int | None = None


@dataclass(frozen=True)
class CleanedSegment:
    """Cleaned segment with exact 0-based Unicode offsets into ``canonical_text``."""

    text: str
    page_start: int | None
    page_end: int | None
    section_path: tuple[str, ...]
    char_start: int
    char_end: int


@dataclass(frozen=True)
class CleanedDocument:
    """Canonical cleaned document ready for chunking in Milestone 2.4.

    ``char_start`` (inclusive) and ``char_end`` (exclusive) on every
    ``CleanedSegment`` are 0-based Python ``str`` Unicode codepoint offsets
    into ``canonical_text`` (``canonical_text[s.char_start:s.char_end] == s.text``).
    """

    canonical_text: str
    segments: list[CleanedSegment]
    extractor_name: str
    extractor_version: str
    cleaner_version: str
    page_count: int | None = None
