"""Unit tests for the Phase 2.1 PDF evaluation scoring and normalization rules."""

from pathlib import Path

import pytest

from scripts.pdf_eval import (
    SampleSpec,
    normalize_for_text_score,
    parse_reference_table_rows,
    score_table_rows,
    score_text,
    verify_sample_files,
)


def test_normalize_ignores_dot_leaders_line_wrapping_and_cell_delimiters() -> None:
    ref = "Chapter 1\tOverview\n1.1 Background | Methods\n"
    ext = "Chapter 1 . . . . . Overview\r\n1.1 Background.....Methods"
    assert normalize_for_text_score(ref) == normalize_for_text_score(ext)


def test_parse_reference_table_rows_treats_tabs_and_pipes_equally() -> None:
    ref = (
        "Heading line without separators\n"
        "Metric\tValue\tUnit\n"
        "Latency | 12.5 | ms\n"
        "Throughput\t400 | req/s\n"
    )
    rows = parse_reference_table_rows(ref)
    assert rows == [
        ["Metric", "Value", "Unit"],
        ["Latency", "12.5", "ms"],
        ["Throughput", "400", "req/s"],
    ]


def test_score_text_detects_reading_order_scrambling() -> None:
    ref = "left one left two left three right one right two right three"
    # Interleaved two-column extraction: same words, scrambled reading order.
    ext = "left one right one left two right two left three right three"
    score = score_text(ref, ext)
    assert score.word_bag_f1 == 100.0
    assert score.word_order_accuracy < 80.0
    assert score.order_gap > 20.0


def test_score_table_rows_text_and_structured() -> None:
    ref = "ColA\tColB\nAlpha | 100\nBeta\t200\n"
    rows = parse_reference_table_rows(ref)
    ext_text = "ColA   ColB\nAlpha  100\nBeta   200\n"
    structured: list[list[list[str | None]]] = [
        [["ColA", "ColB"], ["Alpha", "100"], ["Beta", "200"]]
    ]
    ts = score_table_rows(rows, ext_text, structured)
    assert ts.ref_row_count == 3
    assert ts.ref_cell_count == 6
    assert ts.text_cell_recall == 100.0
    assert ts.text_row_line_preservation == 100.0
    assert ts.structured_cell_recall == 100.0


def test_verify_sample_files_reports_missing(tmp_path: Path) -> None:
    samples_dir = tmp_path / "samples"
    ref_dir = tmp_path / "reference"
    samples_dir.mkdir()
    ref_dir.mkdir()
    (samples_dir / "a.pdf").write_bytes(b"%PDF-1.4")

    specs = (
        SampleSpec(pdf_name="a.pdf", reference_name="a.txt", page_number=1),
        SampleSpec(pdf_name="b.pdf", reference_name=None, page_number=None),
    )
    missing = verify_sample_files(samples_dir, ref_dir, specs)
    assert len(missing) == 2
    assert str(ref_dir / "a.txt") in missing
    assert str(samples_dir / "b.pdf") in missing


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("caf\u00e9", "cafe\u0301"),  # NFC normalization
        ("foo\u00adbar", "foobar"),  # soft hyphen removed
    ],
)
def test_unicode_normalization(a: str, b: str) -> None:
    assert normalize_for_text_score(a) == normalize_for_text_score(b)
