"""Structure-aware document chunker using the bundled BAAI/bge-small-en-v1.5 tokenizer.

Invariants:
* Offline-only: loads the bundled ``tokenizer.json`` from disk (zero network calls).
* Hard cap: every emitted chunk satisfies ``1 <= token_count <= chunk_max_tokens <= 512``
  including overlap and ``[CLS]``/``[SEP]`` special tokens (``add_special_tokens=True``).
* Exact offsets: every chunk is an exact slice of ``cleaned.canonical_text`` so
  ``cleaned.canonical_text[chunk.char_start:chunk.char_end] == chunk.content``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from tokenizers import Tokenizer

from app.core.config import Settings
from app.ingestion.models import CleanedDocument, CleanedSegment

HARD_MAX_TOKENS = 512
TOKENIZER_ASSET_PATH = (
    Path(__file__).resolve().parent / "assets" / "bge-small-en-v1.5" / "tokenizer.json"
)

_PARA_SEP_RE = re.compile(r"\n\s*\n+")
_LINE_SEP_RE = re.compile(r"\n+")
_SENT_SEP_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_SEP_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class DraftChunk:
    chunk_index: int
    content: str
    token_count: int
    char_start: int
    char_end: int
    page_start: int | None
    page_end: int | None
    section_path: tuple[str, ...]


@dataclass(frozen=True)
class _TextSpan:
    start: int
    end: int
    section_path: tuple[str, ...]


@lru_cache(maxsize=1)
def get_bge_tokenizer() -> Tokenizer:
    """Load the bundled BAAI/bge-small-en-v1.5 tokenizer once with truncation disabled."""
    tok = Tokenizer.from_file(str(TOKENIZER_ASSET_PATH))
    tok.no_truncation()
    tok.no_padding()
    return tok


def count_tokens(text: str) -> int:
    """Count exact BAAI/bge-small-en-v1.5 tokens including ``[CLS]`` and ``[SEP]``."""
    return len(get_bge_tokenizer().encode(text, add_special_tokens=True).ids)


def _trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def _split_by_regex(
    text: str,
    start: int,
    end: int,
    pattern: re.Pattern[str],
) -> list[tuple[int, int]]:
    pieces: list[tuple[int, int]] = []
    pos = start
    for match in pattern.finditer(text, start, end):
        trimmed = _trim_span(text, pos, match.start())
        if trimmed is not None:
            pieces.append(trimmed)
        pos = match.end()
    tail = _trim_span(text, pos, end)
    if tail is not None:
        pieces.append(tail)
    return pieces


def _split_oversized_span(
    canonical_text: str,
    start: int,
    end: int,
    *,
    max_tokens: int,
    level: int = 0,
) -> list[tuple[int, int]]:
    """Recursively split a span until every sub-span fits within ``max_tokens``."""
    trimmed = _trim_span(canonical_text, start, end)
    if trimmed is None:
        return []
    s, e = trimmed
    if count_tokens(canonical_text[s:e]) <= max_tokens:
        return [(s, e)]

    separators = (_PARA_SEP_RE, _LINE_SEP_RE, _SENT_SEP_RE, _WORD_SEP_RE)
    if level < len(separators):
        sub_spans = _split_by_regex(canonical_text, s, e, separators[level])
        if len(sub_spans) > 1:
            result: list[tuple[int, int]] = []
            for sub_s, sub_e in sub_spans:
                result.extend(
                    _split_oversized_span(
                        canonical_text,
                        sub_s,
                        sub_e,
                        max_tokens=max_tokens,
                        level=level + 1,
                    )
                )
            return result
        return _split_oversized_span(
            canonical_text,
            s,
            e,
            max_tokens=max_tokens,
            level=level + 1,
        )

    # Last-resort binary-search character split for giant unbroken tokens (e.g. URLs/base64).
    result = []
    cur = s
    while cur < e:
        lo = cur + 1
        hi = e
        best = lo
        while lo <= hi:
            mid = (lo + hi) // 2
            if count_tokens(canonical_text[cur:mid]) <= max_tokens:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        piece = _trim_span(canonical_text, cur, best)
        if piece is not None:
            result.append(piece)
        cur = best
    return result


def _provenance_for_range(
    segments: list[CleanedSegment],
    char_start: int,
    char_end: int,
) -> tuple[int | None, int | None, tuple[str, ...]]:
    overlapping = [s for s in segments if s.char_end > char_start and s.char_start < char_end]
    if not overlapping:
        return None, None, ()

    pages = [p for s in overlapping for p in (s.page_start, s.page_end) if p is not None]
    page_start = min(pages) if pages else None
    page_end = max(pages) if pages else None

    section_path: tuple[str, ...] = overlapping[0].section_path
    if not section_path:
        for seg in overlapping[1:]:
            if seg.section_path:
                section_path = seg.section_path
                break
    return page_start, page_end, section_path


def chunk_document(cleaned: CleanedDocument, settings: Settings) -> list[DraftChunk]:
    """Split ``cleaned`` into overlapping chunks with exact offsets and provenance."""
    canonical = cleaned.canonical_text
    if not canonical.strip():
        return []

    max_tokens = min(settings.chunk_max_tokens, HARD_MAX_TOKENS)
    target_tokens = min(settings.chunk_target_tokens, max_tokens)
    overlap_tokens = min(settings.chunk_overlap_tokens, max(0, max_tokens - 16))

    # Build atomic spans strictly within each CleanedSegment so every span fits <= max_tokens.
    spans: list[_TextSpan] = []
    for seg in cleaned.segments:
        for s, e in _split_oversized_span(
            canonical,
            seg.char_start,
            seg.char_end,
            max_tokens=max_tokens,
        ):
            spans.append(_TextSpan(start=s, end=e, section_path=seg.section_path))

    if not spans:
        return []

    chunks: list[DraftChunk] = []
    idx = 0
    n_spans = len(spans)

    while idx < n_spans:
        win_start = idx
        win_end = win_start
        best_tokens = 0

        while win_end < n_spans:
            if (
                win_end > win_start
                and spans[win_end].section_path != spans[win_end - 1].section_path
                and best_tokens >= target_tokens // 2
            ):
                break

            cand_slice = canonical[spans[win_start].start : spans[win_end].end]
            cand_tokens = count_tokens(cand_slice)
            if cand_tokens > max_tokens:
                if win_end == win_start:
                    raise RuntimeError(
                        f"Atomic span exceeded max_tokens ({cand_tokens} > {max_tokens})"
                    )
                break

            best_tokens = cand_tokens
            win_end += 1
            if best_tokens >= target_tokens:
                break

        char_start = spans[win_start].start
        char_end = spans[win_end - 1].end
        content = canonical[char_start:char_end]
        token_count = count_tokens(content)
        if token_count > HARD_MAX_TOKENS:
            raise RuntimeError(
                f"Chunk exceeded hard 512-token limit ({token_count} > {HARD_MAX_TOKENS})"
            )

        page_start, page_end, section_path = _provenance_for_range(
            cleaned.segments,
            char_start,
            char_end,
        )
        chunks.append(
            DraftChunk(
                chunk_index=len(chunks),
                content=content,
                token_count=token_count,
                char_start=char_start,
                char_end=char_end,
                page_start=page_start,
                page_end=page_end,
                section_path=section_path,
            )
        )

        if win_end >= n_spans:
            break

        # Compute overlap window strictly within the same section and guaranteeing forward progress.
        next_idx = win_end
        if overlap_tokens > 0 and spans[win_end].section_path == spans[win_end - 1].section_path:
            ov = win_end - 1
            while ov > win_start:
                ov_slice = canonical[spans[ov].start : spans[win_end - 1].end]
                combined_slice = canonical[spans[ov].start : spans[win_end].end]
                if (
                    count_tokens(ov_slice) <= overlap_tokens
                    and count_tokens(combined_slice) <= max_tokens
                ):
                    next_idx = ov
                    ov -= 1
                else:
                    break
            next_idx = max(next_idx, win_start + 1)

        idx = next_idx

    return chunks
