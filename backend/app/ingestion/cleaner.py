"""Text cleaning and conservative running header/footer removal.

Recorded Phase 2.3 rules:
* ``pypdfium2`` emits ASCII STX (``\\x02``) for some hyphen glyphs (observed on
  ``06_Paper.pdf``). Line-break ``\\x02`` hyphenation rejoins split words;
  intra-word ``\\x02`` is normalized to ASCII ``-``.
* Conservative running header/footer removal only operates on documents with
  >= 3 pages, inspects only top/bottom edge lines, requires running-margin
  signals (digits, header separators, or multi-word running titles), and
  explicitly protects repeated real section headings.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

from app.ingestion.models import CleanedDocument, CleanedSegment, ExtractedDocument

CLEANER_VERSION = "1.0.0"

# Line-break \x02 hyphenation: e.g. "simulta\x02\nneously" -> "simultaneously"
_STX_LINEBREAK_RE = re.compile(r"([A-Za-z])\x02[ \t]*\n[ \t]*([a-z])")
# Intra-word \x02 hyphen glyph: e.g. "Infrastructure-as\x02Code" -> "Infrastructure-as-Code"
_STX_INTRAWORD_RE = re.compile(r"(?<=\w)\x02(?=\w)")
# Conservative ASCII line-break de-hyphenation: lowercase continuation only.
_ASCII_LINEBREAK_HYPHEN_RE = re.compile(r"([A-Za-z]{2,})-[ \t]*\n[ \t]*([a-z]{2,})")
# Disallowed control chars (keep \n and \t).
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TRAILING_SPACES_RE = re.compile(r"[ \t]+\n")
_MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")

# Running header/footer helpers.
# Roman numerals are limited to I..XXIX so author initials like "D. Toprani" or
# "M. Smith" are not mistaken for section numbers 500/1000.
_PROTECTED_HEADING_RE = re.compile(
    r"^\s*(?:#+\s+|(?:chapter|section|part|appendix)\b|"
    r"(?:X{1,2}(?:IX|IV|V?I{0,3})|IX|IV|V?I{1,3})\.\s+|(?:\d+\.)+\d*\s+)",
    re.IGNORECASE,
)
_PURE_PAGE_NUM_RE = re.compile(
    r"^\s*[-\u2013\u2014]?\s*(?:page\s+)?\d+(?:\s*(?:/|of)\s*\d+)?\s*[-\u2013\u2014]?\s*$",
    re.IGNORECASE,
)
_DIGITS_RE = re.compile(r"\d+")
_RUNNING_MARKER_RE = re.compile(
    r"[:|\u2014\u2013\u2022\u00a9]|\b(?:confidential|draft|copyright)\b",
    re.IGNORECASE,
)
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(raw: str) -> str:
    """Clean a single text block while preserving paragraph/line structure."""
    text = unicodedata.normalize("NFC", raw)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\ufeff", "").replace("\u200b", "").replace("\u00ad", "")

    # Normalize \x02 hyphen glyphs before stripping remaining control characters.
    text = _STX_LINEBREAK_RE.sub(r"\1\2", text)
    text = _STX_INTRAWORD_RE.sub("-", text)

    # Strip NUL and remaining non-printable control characters (keep \n and \t).
    text = _CONTROL_CHARS_RE.sub("", text)

    # Conservative line-break de-hyphenation (only when lowercase continues).
    text = _ASCII_LINEBREAK_HYPHEN_RE.sub(r"\1\2", text)

    text = _TRAILING_SPACES_RE.sub("\n", text)
    text = _MULTI_BLANK_LINES_RE.sub("\n\n", text)
    return text.strip()


def _edge_signature(line: str) -> str | None:
    """Return a normalized signature if ``line`` looks like a running header/footer."""
    stripped = line.strip()
    if not stripped or len(stripped) > 160:
        return None
    if _PROTECTED_HEADING_RE.match(stripped):
        return None
    if _PURE_PAGE_NUM_RE.match(stripped):
        return "__PAGE_NUM__"

    has_digit = bool(_DIGITS_RE.search(stripped))
    has_marker = bool(_RUNNING_MARKER_RE.search(stripped))
    word_count = len(stripped.split())
    if not (has_digit or has_marker or word_count >= 6):
        return None

    # Unify alternating even/odd page-number placement (e.g. "69176 VOLUME 13, 2025"
    # and "VOLUME 13, 2025 69177" both normalize to the same sorted token signature).
    core = _DIGITS_RE.sub("#", stripped).lower()
    tokens = sorted(_WHITESPACE_RE.sub(" ", core).strip().split())
    return " ".join(tokens) or "__PAGE_NUM__"


def strip_running_headers_and_footers(pages: list[str]) -> list[str]:
    """Conservatively remove repeated running headers/footers across multi-page docs.

    * No-op for documents with fewer than 3 pages.
    * Checks only the first and last non-empty lines of each page.
    * Removes an edge line only if its normalized signature appears on at least
      ``max(3, ceil(0.5 * len(pages)))`` pages and passes ``_edge_signature``.
    """
    if len(pages) < 3:
        return list(pages)

    min_pages = max(3, math.ceil(0.5 * len(pages)))
    page_lines: list[list[str]] = [
        [ln for ln in p.replace("\r\n", "\n").replace("\r", "\n").splitlines()] for p in pages
    ]

    top_sigs: Counter[str] = Counter()
    bottom_sigs: Counter[str] = Counter()
    top_indices: list[int | None] = []
    bottom_indices: list[int | None] = []

    for lines in page_lines:
        non_empty = [idx for idx, ln in enumerate(lines) if ln.strip()]
        if not non_empty:
            top_indices.append(None)
            bottom_indices.append(None)
            continue
        t_idx = non_empty[0]
        b_idx = non_empty[-1]
        top_indices.append(t_idx)
        bottom_indices.append(b_idx if b_idx != t_idx else None)

        t_sig = _edge_signature(lines[t_idx])
        if t_sig is not None:
            top_sigs[t_sig] += 1
        if b_idx != t_idx:
            b_sig = _edge_signature(lines[b_idx])
            if b_sig is not None:
                bottom_sigs[b_sig] += 1

    repeating_headers = {sig for sig, cnt in top_sigs.items() if cnt >= min_pages}
    repeating_footers = {sig for sig, cnt in bottom_sigs.items() if cnt >= min_pages}

    if not repeating_headers and not repeating_footers:
        return list(pages)

    cleaned_pages: list[str] = []
    for lines, top_i, bot_i in zip(page_lines, top_indices, bottom_indices, strict=True):
        drop: set[int] = set()
        if top_i is not None:
            sig = _edge_signature(lines[top_i])
            if sig in repeating_headers:
                drop.add(top_i)
        if bot_i is not None:
            sig = _edge_signature(lines[bot_i])
            if sig in repeating_footers:
                drop.add(bot_i)
        kept = [ln for idx, ln in enumerate(lines) if idx not in drop]
        cleaned_pages.append("\n".join(kept))

    return cleaned_pages


def clean_extracted_document(extracted: ExtractedDocument) -> CleanedDocument:
    """Clean all segments of an ``ExtractedDocument`` and build ``canonical_text``."""
    raw_texts = [seg.text for seg in extracted.segments]
    # Apply conservative running header/footer removal for page-segmented documents (PDFs).
    is_paged = len(extracted.segments) >= 3 and all(
        seg.page_start is not None for seg in extracted.segments
    )
    if is_paged:
        raw_texts = strip_running_headers_and_footers(raw_texts)

    cleaned_segments: list[CleanedSegment] = []
    parts: list[str] = []
    cursor = 0

    for seg, raw_text in zip(extracted.segments, raw_texts, strict=True):
        cleaned = clean_text(raw_text)
        if not cleaned:
            continue
        if parts:
            cursor += 2  # "\n\n" separator between segments
        char_start = cursor
        char_end = char_start + len(cleaned)
        cleaned_segments.append(
            CleanedSegment(
                text=cleaned,
                page_start=seg.page_start,
                page_end=seg.page_end,
                section_path=seg.section_path,
                char_start=char_start,
                char_end=char_end,
            )
        )
        parts.append(cleaned)
        cursor = char_end

    canonical_text = "\n\n".join(parts)
    return CleanedDocument(
        canonical_text=canonical_text,
        segments=cleaned_segments,
        extractor_name=extracted.extractor_name,
        extractor_version=extracted.extractor_version,
        cleaner_version=CLEANER_VERSION,
        page_count=extracted.page_count,
    )
