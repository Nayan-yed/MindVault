"""Reproducible benchmark for permissively licensed PDF extractors.

Compares ``pypdfium2``, ``pypdf``, and ``pdfplumber`` on user-supplied sample PDFs
against UTF-8 reference texts. Libraries are imported lazily so this module and its
scoring unit tests can run without adding all three PDF libraries to runtime deps.

Usage (isolated uv environment):
    uv run --with pypdfium2 --with pypdf --with pdfplumber \
        python -m scripts.pdf_eval \
        --samples-dir C:\\mindvault-samples \
        --reference-dir C:\\mindvault-samples\\reference
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import re
import statistics
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

# Expected sample set for Phase 2.1 evaluation (1-indexed page numbers).
EXPECTED_SAMPLES: tuple[SampleSpec, ...] = ()

_DOT_LEADER_RE = re.compile(r"(?:\.\s*){3,}|…+")
_CELL_SPLIT_RE = re.compile(r"[\t|]+")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class SampleSpec:
    pdf_name: str
    reference_name: str | None
    page_number: int | None  # 1-indexed viewer page number
    is_synthetic: bool = False
    notes: str = ""


DEFAULT_SAMPLES: tuple[SampleSpec, ...] = (
    SampleSpec(
        pdf_name="01_Tables.pdf",
        reference_name="tables_page1.txt",
        page_number=1,
        notes="Table-heavy layout",
    ),
    SampleSpec(
        pdf_name="02_Book_Excerpt.pdf",
        reference_name="excerpt_page1.txt",
        page_number=1,
        notes="Book excerpt / TOC dot leaders",
    ),
    SampleSpec(
        pdf_name="03_Scanned.pdf",
        reference_name=None,
        page_number=None,
        is_synthetic=True,
        notes="Synthetic image-only scanned PDF (no reference; expected no extractable text)",
    ),
    SampleSpec(
        pdf_name="04_NonEnglish.pdf",
        reference_name="nonenglish_page1.txt",
        page_number=1,
        notes="Non-English Unicode script",
    ),
    SampleSpec(
        pdf_name="05_Novel.pdf",
        reference_name="novel_page15.txt",
        page_number=15,
        is_synthetic=True,
        notes="Synthetic multi-page novel; scored on viewer page 15",
    ),
    SampleSpec(
        pdf_name="06_Paper.pdf",
        reference_name="paper_page2.txt",
        page_number=2,
        notes="Academic paper (multi-column reading order)",
    ),
)


@dataclass(frozen=True)
class TextScore:
    char_similarity: float
    word_order_accuracy: float
    word_bag_f1: float
    order_gap: float
    ref_chars: int
    ext_chars: int
    ref_words: int
    ext_words: int


@dataclass(frozen=True)
class TableScore:
    ref_row_count: int
    ref_cell_count: int
    text_cell_recall: float
    text_row_line_preservation: float
    structured_cell_recall: float | None


def normalize_for_text_score(text: str) -> str:
    """Normalize text for prose/accuracy scoring.

    - Unicode NFC normalization
    - Remove BOM and zero-width characters
    - Strip table-of-contents dot leaders (``.....``, ``. . . .``, ``…``)
    - Treat both ``\\t`` and ``|`` as neutral separators
    - Ignore line wrapping by collapsing all whitespace to single spaces
    """
    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\ufeff", "").replace("\u200b", "").replace("\u00ad", "")
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _DOT_LEADER_RE.sub(" ", normalized)
    normalized = normalized.replace("\t", " ").replace("|", " ")
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized


def _normalize_cell(cell: str) -> str:
    return normalize_for_text_score(cell)


def parse_reference_table_rows(ref_text: str) -> list[list[str]]:
    """Parse table rows from reference text where cells are separated by tabs or ``|``."""
    rows: list[list[str]] = []
    text = unicodedata.normalize("NFC", ref_text).replace("\r\n", "\n").replace("\r", "\n")
    for raw_line in text.splitlines():
        if "\t" not in raw_line and "|" not in raw_line:
            continue
        cells = [_normalize_cell(c) for c in _CELL_SPLIT_RE.split(raw_line)]
        cells = [c for c in cells if c]
        if len(cells) >= 2:
            rows.append(cells)
    return rows


def score_text(reference: str, extracted: str) -> TextScore:
    """Compute character similarity, reading-order word accuracy, and bag-of-words F1."""
    ref_norm = normalize_for_text_score(reference)
    ext_norm = normalize_for_text_score(extracted)

    char_sim = SequenceMatcher(None, ref_norm, ext_norm, autojunk=False).ratio()

    ref_words = ref_norm.split()
    ext_words = ext_norm.split()
    word_order = SequenceMatcher(None, ref_words, ext_words, autojunk=False).ratio()

    ref_counts = Counter(ref_words)
    ext_counts = Counter(ext_words)
    overlap = sum((ref_counts & ext_counts).values())
    if not ref_words and not ext_words:
        bag_f1 = 1.0
    elif not ref_words or not ext_words:
        bag_f1 = 0.0
    else:
        precision = overlap / len(ext_words)
        recall = overlap / len(ref_words)
        bag_f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return TextScore(
        char_similarity=round(char_sim * 100, 2),
        word_order_accuracy=round(word_order * 100, 2),
        word_bag_f1=round(bag_f1 * 100, 2),
        order_gap=round((bag_f1 - word_order) * 100, 2),
        ref_chars=len(ref_norm),
        ext_chars=len(ext_norm),
        ref_words=len(ref_words),
        ext_words=len(ext_words),
    )


def score_table_rows(
    ref_rows: list[list[str]],
    extracted_text: str,
    structured_tables: list[list[list[str | None]]] | None = None,
) -> TableScore:
    """Score table cell recall and single-line row preservation."""
    total_cells = sum(len(row) for row in ref_rows)
    if not ref_rows or total_cells == 0:
        return TableScore(
            ref_row_count=0,
            ref_cell_count=0,
            text_cell_recall=0.0,
            text_row_line_preservation=0.0,
            structured_cell_recall=None,
        )

    ext_norm = normalize_for_text_score(extracted_text)

    # Sequential order-preserving cell scan across normalized extracted text.
    cursor = 0
    matched_cells = 0
    for row in ref_rows:
        for cell in row:
            pos = ext_norm.find(cell, cursor)
            if pos != -1:
                matched_cells += 1
                cursor = pos + len(cell)
            elif cell in ext_norm:
                # Present out of order: count half credit? No, track strict in-order recall
                # by falling back only when not found after cursor? Keep strict in-order!
                pass

    # Row-line preservation: all cells of a reference row appear in order on the same line.
    ext_lines = [
        normalize_for_text_score(line)
        for line in extracted_text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
        if line.strip()
    ]
    preserved_rows = 0
    for row in ref_rows:
        for line in ext_lines:
            pos = 0
            ok = True
            for cell in row:
                found = line.find(cell, pos)
                if found == -1:
                    ok = False
                    break
                pos = found + len(cell)
            if ok:
                preserved_rows += 1
                break

    structured_recall: float | None = None
    if structured_tables is not None:
        flat_cells: list[str] = []
        for table in structured_tables:
            for srow in table:
                for scell in srow:
                    if scell:
                        flat_cells.append(_normalize_cell(scell))
        joined_struct = " || ".join(flat_cells)
        struct_matched = 0
        s_cursor = 0
        for row in ref_rows:
            for cell in row:
                pos = joined_struct.find(cell, s_cursor)
                if pos != -1:
                    struct_matched += 1
                    s_cursor = pos + len(cell)
        structured_recall = round((struct_matched / total_cells) * 100, 2)

    return TableScore(
        ref_row_count=len(ref_rows),
        ref_cell_count=total_cells,
        text_cell_recall=round((matched_cells / total_cells) * 100, 2),
        text_row_line_preservation=round((preserved_rows / len(ref_rows)) * 100, 2),
        structured_cell_recall=structured_recall,
    )


def verify_sample_files(
    samples_dir: Path,
    reference_dir: Path,
    specs: tuple[SampleSpec, ...] = DEFAULT_SAMPLES,
) -> list[str]:
    """Return a list of missing expected sample/reference file paths."""
    missing: list[str] = []
    for spec in specs:
        pdf_path = samples_dir / spec.pdf_name
        if not pdf_path.is_file():
            missing.append(str(pdf_path))
        if spec.reference_name is not None:
            ref_path = reference_dir / spec.reference_name
            if not ref_path.is_file():
                missing.append(str(ref_path))
    return missing


def extract_pypdfium2(pdf_path: Path) -> list[str]:
    import pypdfium2 as pdfium  # type: ignore[import-not-found]

    doc = pdfium.PdfDocument(str(pdf_path))
    pages: list[str] = []
    try:
        for i in range(len(doc)):
            page = doc[i]
            textpage = page.get_textpage()
            try:
                pages.append(str(textpage.get_text_bounded()))
            finally:
                textpage.close()
                page.close()
    finally:
        doc.close()
    return pages


def extract_pypdf(pdf_path: Path) -> list[str]:
    from pypdf import PdfReader  # type: ignore[import-not-found]

    reader = PdfReader(str(pdf_path))
    return [str(page.extract_text() or "") for page in reader.pages]


def extract_pdfplumber(
    pdf_path: Path,
) -> tuple[list[str], list[list[list[list[str | None]]]]]:
    import pdfplumber  # type: ignore[import-not-found]

    pages_text: list[str] = []
    pages_tables: list[list[list[list[str | None]]]] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            pages_text.append(str(page.extract_text() or ""))
            pages_tables.append(page.extract_tables() or [])
    return pages_text, pages_tables


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def run_benchmark(
    samples_dir: Path,
    reference_dir: Path,
    runs: int = 3,
    specs: tuple[SampleSpec, ...] = DEFAULT_SAMPLES,
) -> dict[str, Any]:
    missing = verify_sample_files(samples_dir, reference_dir, specs)
    if missing:
        raise FileNotFoundError(f"Missing expected files: {', '.join(missing)}")

    versions = {
        "pypdfium2": _pkg_version("pypdfium2"),
        "pypdf": _pkg_version("pypdf"),
        "pdfplumber": _pkg_version("pdfplumber"),
        "pdfminer.six": _pkg_version("pdfminer.six"),
    }

    results: dict[str, Any] = {
        "versions": versions,
        "runs_per_sample": runs,
        "samples": [],
    }

    for spec in specs:
        pdf_path = samples_dir / spec.pdf_name
        ref_text: str | None = None
        ref_rows: list[list[str]] = []
        if spec.reference_name is not None:
            ref_text = (reference_dir / spec.reference_name).read_text(encoding="utf-8")
            ref_rows = parse_reference_table_rows(ref_text)

        sample_entry: dict[str, Any] = {
            "pdf_name": spec.pdf_name,
            "reference_name": spec.reference_name,
            "scored_page": spec.page_number,
            "is_synthetic": spec.is_synthetic,
            "notes": spec.notes,
            "libraries": {},
        }

        for lib_name in ("pypdfium2", "pypdf", "pdfplumber"):
            timings_ms: list[float] = []
            pages_text: list[str] = []
            pages_tables: list[list[list[list[str | None]]]] | None = None

            for _ in range(runs):
                t0 = time.perf_counter()
                if lib_name == "pypdfium2":
                    pages_text = extract_pypdfium2(pdf_path)
                elif lib_name == "pypdf":
                    pages_text = extract_pypdf(pdf_path)
                else:
                    pages_text, pages_tables = extract_pdfplumber(pdf_path)
                timings_ms.append((time.perf_counter() - t0) * 1000.0)

            median_ms = round(statistics.median(timings_ms), 2)
            page_count = len(pages_text)
            pages_per_sec = round(page_count / (median_ms / 1000.0), 2) if median_ms > 0 else 0.0

            lib_result: dict[str, Any] = {
                "page_count": page_count,
                "median_ms": median_ms,
                "pages_per_sec": pages_per_sec,
            }

            if spec.reference_name is None or spec.page_number is None or ref_text is None:
                all_raw = "".join(pages_text)
                all_norm = normalize_for_text_score(all_raw)
                lib_result["scanned_summary"] = {
                    "raw_chars": len(all_raw),
                    "non_whitespace_chars": len(all_norm.replace(" ", "")),
                    "word_count": len(all_norm.split()) if all_norm else 0,
                    "is_empty": len(all_norm) == 0,
                }
            else:
                idx = spec.page_number - 1
                page_text = pages_text[idx] if 0 <= idx < len(pages_text) else ""
                lib_result["text_score"] = asdict(score_text(ref_text, page_text))
                if ref_rows:
                    struct_tables = (
                        pages_tables[idx]
                        if pages_tables is not None and 0 <= idx < len(pages_tables)
                        else None
                    )
                    lib_result["table_score"] = asdict(
                        score_table_rows(ref_rows, page_text, struct_tables)
                    )

            sample_entry["libraries"][lib_name] = lib_result

        results["samples"].append(sample_entry)

    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark PDF extractors on MindVault samples.")
    parser.add_argument("--samples-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args(argv)

    data = run_benchmark(args.samples_dir, args.reference_dir, runs=args.runs)
    print(json.dumps(data, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
