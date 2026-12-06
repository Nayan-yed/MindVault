"""Tests for Milestone 2.3 extractors, cleaner, limits, hostile inputs, and beat expires."""

from __future__ import annotations

import uuid
import zipfile
from pathlib import Path

import docx
import httpx
import pytest
from sqlalchemy import create_engine as create_sync_engine
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.ingestion.cleaner import (
    CLEANER_VERSION,
    clean_text,
    strip_running_headers_and_footers,
)
from app.ingestion.extractors.registry import extract_and_clean
from app.models.document import Document
from app.models.ingestion_job import IngestionJob
from app.services.ingestion_service import PermanentIngestionError, execute_ingestion_job
from app.workers.celery_app import celery_app
from tests.conftest import TEST_ORIGIN, make_settings


def _build_minimal_pdf(pages_text: list[str], *, encrypted: bool = False) -> bytes:
    """Build a minimal valid PDF 1.4 binary with one page per entry in ``pages_text``."""
    objects: list[bytes] = []
    # Object 1: Catalog, Object 2: Pages, Object 3: Helvetica font
    page_obj_nums: list[int] = []
    next_obj = 4
    page_entries: list[tuple[int, int, bytes]] = []
    for text in pages_text:
        page_num = next_obj
        content_num = next_obj + 1
        next_obj += 2
        page_obj_nums.append(page_num)
        if text:
            # Wrap long text onto multiple lines so it stays inside the 612pt MediaBox.
            wrapped = [text[i : i + 75] for i in range(0, len(text), 75)]
            ops = ["BT /F1 10 Tf 50 740 Td"]
            for idx_line, line in enumerate(wrapped):
                escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
                if idx_line > 0:
                    ops.append("0 -12 Td")
                ops.append(f"({escaped}) Tj")
            ops.append("ET\n")
            stream = " ".join(ops).encode("latin-1")
        else:
            stream = b""
        page_entries.append((page_num, content_num, stream))

    kids = " ".join(f"{n} 0 R" for n in page_obj_nums)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(page_obj_nums)} >>\nendobj\n".encode()
    )
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")

    for page_num, content_num, stream in page_entries:
        objects.append(
            f"{page_num} 0 obj\n"
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_num} 0 R >>\n"
            f"endobj\n".encode()
        )
        objects.append(
            f"{content_num} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode()
            + stream
            + b"endstream\nendobj\n"
        )

    encrypt_ref = ""
    if encrypted:
        enc_num = next_obj
        next_obj += 1
        # Minimal Standard V1/R2 encryption dictionary with dummy O/U entries;
        # PDFium immediately rejects it with FPDF_ERR_PASSWORD.
        objects.append(
            f"{enc_num} 0 obj\n"
            f"<< /Filter /Standard /V 1 /R 2 /P -4 "
            f"/O <{'00' * 32}> /U <{'00' * 32}> >>\n"
            f"endobj\n".encode()
        )
        encrypt_ref = f" /Encrypt {enc_num} 0 R"

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode())
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode())
    out.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R{encrypt_ref} >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode()
    )
    return bytes(out)


# ---------------------------------------------------------------------------
# Cleaner unit tests (\x02 hyphen rule, running headers/footers, Unicode)
# ---------------------------------------------------------------------------


def test_cleaner_stx_hyphen_rule_with_06_paper_examples() -> None:
    assert clean_text("simulta\x02neously") == "simulta-neously"
    assert clean_text("simulta\x02\nneously") == "simultaneously"
    assert clean_text("orchestra\x02tion") == "orchestra-tion"
    assert clean_text("Infrastructure-as\x02Code") == "Infrastructure-as-Code"
    # Stray \x02 outside words is stripped cleanly.
    assert clean_text("hello \x02 world") == "hello  world"


def test_running_header_and_footer_removal_with_06_paper_examples() -> None:
    header = (
        "D. Toprani, V. K. Madisetti: LLM Agentic Workflow for Automated "
        "Vulnerability Detection and Remediation"
    )
    pages = [
        "Title page body paragraph.\nCreative Commons footer.",
        f"{header}\nBody page 2 line A.\nBody page 2 line B.\n69176 VOLUME 13, 2025",
        f"{header}\nBody page 3 line A.\nVOLUME 13, 2025 69177",
        f"{header}\nBody page 4 line A.\n69178 VOLUME 13, 2025",
        f"{header}\nBody page 5 line A.\nVOLUME 13, 2025 69179",
    ]
    cleaned = strip_running_headers_and_footers(pages)
    assert cleaned[0] == pages[0]
    for idx in range(1, 5):
        assert header not in cleaned[idx]
        assert "VOLUME 13, 2025" not in cleaned[idx]
        assert f"Body page {idx + 1} line A." in cleaned[idx]


def test_repeated_real_headings_are_not_deleted() -> None:
    pages = [
        "Summary\nFirst project summary body.\nEnd of page one.",
        "Summary\nSecond project summary body.\nEnd of page two.",
        "Summary\nThird project summary body.\nEnd of page three.",
        "Summary\nFourth project summary body.\nEnd of page four.",
    ]
    cleaned = strip_running_headers_and_footers(pages)
    for idx, page in enumerate(cleaned):
        assert page.startswith("Summary\n"), f"Heading deleted on page {idx + 1}: {page!r}"

    # Numbered / chapter / Roman headings are also protected even if they contain digits or colons.
    numbered_pages = [
        "Chapter 1: Overview\nBody A.",
        "Chapter 2: Overview\nBody B.",
        "Chapter 3: Overview\nBody C.",
        "Chapter 4: Overview\nBody D.",
    ]
    assert strip_running_headers_and_footers(numbered_pages) == numbered_pages


def test_cleaner_unicode_edge_cases() -> None:
    raw = "\ufeffcafe\u0301\u200b\u00ad\x00 line-\nbreak \U0001f680 日本語 مرحبا\r\n\r\n\r\nNext"
    cleaned = clean_text(raw)
    assert "\x00" not in cleaned
    assert "\ufeff" not in cleaned
    assert "\u200b" not in cleaned
    assert "\u00ad" not in cleaned
    assert "caf\u00e9" in cleaned
    assert "linebreak" in cleaned
    assert "\U0001f680 日本語 مرحبا" in cleaned
    assert "\n\n\n" not in cleaned


# ---------------------------------------------------------------------------
# All 5 format extractors + provenance + offsets
# ---------------------------------------------------------------------------


def test_extract_all_five_formats_and_provenance(tmp_path: Path) -> None:
    settings = make_settings(upload_dir=tmp_path / "uploads")

    # 1. PDF (2 pages)
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(_build_minimal_pdf(["First page text", "Second page text"]))
    pdf_doc = extract_and_clean(pdf_path, "application/pdf", settings)
    assert pdf_doc.extractor_name == "pypdfium2"
    assert pdf_doc.cleaner_version == CLEANER_VERSION
    assert pdf_doc.page_count == 2
    assert len(pdf_doc.segments) == 2
    assert pdf_doc.segments[0].page_start == 1
    assert pdf_doc.segments[1].page_start == 2
    for seg in pdf_doc.segments:
        assert pdf_doc.canonical_text[seg.char_start : seg.char_end] == seg.text

    # 2. DOCX (headings + paragraph + table)
    docx_path = tmp_path / "sample.docx"
    d = docx.Document()
    d.add_heading("Architecture", level=1)
    d.add_paragraph("System overview.")
    d.add_heading("Storage", level=2)
    table = d.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Key"
    table.cell(0, 1).text = "Value"
    table.cell(1, 0).text = "Engine"
    table.cell(1, 1).text = "Postgres"
    d.save(str(docx_path))

    docx_doc = extract_and_clean(
        docx_path,
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        settings,
    )
    assert docx_doc.extractor_name == "python-docx"
    assert any(
        s.section_path == ("Architecture",) and "System overview." in s.text
        for s in docx_doc.segments
    )
    assert any(
        s.section_path == ("Architecture", "Storage") and "Postgres" in s.text
        for s in docx_doc.segments
    )
    for seg in docx_doc.segments:
        assert docx_doc.canonical_text[seg.char_start : seg.char_end] == seg.text

    # 3. Markdown
    md_path = tmp_path / "notes.md"
    md_path.write_text(
        "# Guide\n\nIntro paragraph.\n\n## Setup\n\n```python\nprint('ok')\n```\n",
        encoding="utf-8",
    )
    md_doc = extract_and_clean(md_path, "text/markdown", settings)
    assert md_doc.extractor_name == "markdown-it-py"
    assert any(
        s.section_path == ("Guide",) and "Intro paragraph." in s.text for s in md_doc.segments
    )
    assert any(
        s.section_path == ("Guide", "Setup") and "print('ok')" in s.text for s in md_doc.segments
    )
    for seg in md_doc.segments:
        assert md_doc.canonical_text[seg.char_start : seg.char_end] == seg.text

    # 4. HTML (with hostile <script>, <style>, <iframe> stripped)
    html_path = tmp_path / "page.html"
    html_path.write_text(
        "<html><head><style>body{color:red}</style></head><body>"
        "<script>alert('xss')</script>"
        "<iframe src='https://evil.example'>secret</iframe>"
        "<h1>Security</h1><h2>Auth</h2><p>Uses HttpOnly cookies.</p>"
        "</body></html>",
        encoding="utf-8",
    )
    html_doc = extract_and_clean(html_path, "text/html", settings)
    assert html_doc.extractor_name == "beautifulsoup4+lxml"
    assert "alert" not in html_doc.canonical_text
    assert "color:red" not in html_doc.canonical_text
    assert "secret" not in html_doc.canonical_text
    assert any(
        s.section_path == ("Security", "Auth") and "HttpOnly cookies" in s.text
        for s in html_doc.segments
    )
    for seg in html_doc.segments:
        assert html_doc.canonical_text[seg.char_start : seg.char_end] == seg.text

    # 5. TXT (with multi-byte Unicode for exact codepoint offset check)
    txt_path = tmp_path / "plain.txt"
    txt_path.write_text(
        "First paragraph \U0001f680 café.\n\nSecond paragraph 日本語.\n", encoding="utf-8"
    )
    txt_doc = extract_and_clean(txt_path, "text/plain", settings)
    assert len(txt_doc.segments) == 2
    for seg in txt_doc.segments:
        assert txt_doc.canonical_text[seg.char_start : seg.char_end] == seg.text


# ---------------------------------------------------------------------------
# Limits & hostile inputs
# ---------------------------------------------------------------------------


def test_pdf_limits_encrypted_scanned_and_corrupt(tmp_path: Path) -> None:
    # Page count limit
    pdf_3p = tmp_path / "three.pdf"
    pdf_3p.write_bytes(_build_minimal_pdf(["p1", "p2", "p3"]))
    with pytest.raises(PermanentIngestionError) as exc_page:
        extract_and_clean(pdf_3p, "application/pdf", make_settings(max_pdf_pages=2))
    assert exc_page.value.error_code == "PAGE_LIMIT_EXCEEDED"

    # Extracted text size limit
    pdf_long = tmp_path / "long.pdf"
    pdf_long.write_bytes(_build_minimal_pdf(["A" * 200]))
    with pytest.raises(PermanentIngestionError) as exc_text:
        extract_and_clean(pdf_long, "application/pdf", make_settings(max_extracted_text_chars=50))
    assert exc_text.value.error_code == "EXTRACTED_TEXT_LIMIT_EXCEEDED"

    # Scanned / empty PDF -> NO_EXTRACTABLE_TEXT
    pdf_empty = tmp_path / "scanned.pdf"
    pdf_empty.write_bytes(_build_minimal_pdf([""]))
    with pytest.raises(PermanentIngestionError) as exc_scan:
        extract_and_clean(pdf_empty, "application/pdf", make_settings())
    assert exc_scan.value.error_code == "NO_EXTRACTABLE_TEXT"

    # Encrypted PDF -> ENCRYPTED_PDF
    pdf_enc = tmp_path / "encrypted.pdf"
    pdf_enc.write_bytes(_build_minimal_pdf(["secret"], encrypted=True))
    with pytest.raises(PermanentIngestionError) as exc_enc:
        extract_and_clean(pdf_enc, "application/pdf", make_settings())
    assert exc_enc.value.error_code == "ENCRYPTED_PDF"

    # Corrupt PDF -> CORRUPT_PDF
    pdf_bad = tmp_path / "corrupt.pdf"
    pdf_bad.write_bytes(b"%PDF-1.4\nnot-a-real-pdf-body")
    with pytest.raises(PermanentIngestionError) as exc_bad:
        extract_and_clean(pdf_bad, "application/pdf", make_settings())
    assert exc_bad.value.error_code == "CORRUPT_PDF"


def test_docx_zip_bomb_and_corrupt_inputs(tmp_path: Path) -> None:
    docx_mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

    # Zip bomb: tiny compressed file (~5 KB) expanding to 2 MB of zeros.
    bomb_path = tmp_path / "bomb.docx"
    with zipfile.ZipFile(bomb_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("word/document.xml", b"A" * (2 * 1024 * 1024))
    assert bomb_path.stat().st_size < 50_000  # tiny compressed archive

    with pytest.raises(PermanentIngestionError) as exc_bomb:
        extract_and_clean(
            bomb_path,
            docx_mime,
            make_settings(max_docx_uncompressed_bytes=100_000),
        )
    assert exc_bomb.value.error_code == "DOCX_UNCOMPRESSED_LIMIT_EXCEEDED"

    # Corrupt DOCX (not a zip)
    corrupt_docx = tmp_path / "corrupt.docx"
    corrupt_docx.write_bytes(b"PK\x03\x04corrupted-zip-data")
    with pytest.raises(PermanentIngestionError) as exc_corrupt:
        extract_and_clean(corrupt_docx, docx_mime, make_settings())
    assert exc_corrupt.value.error_code == "CORRUPT_DOCX"

    # Invalid UTF-8 in TXT
    bad_utf8 = tmp_path / "bad.txt"
    bad_utf8.write_bytes(b"\xff\xfe\x80invalid")
    with pytest.raises(PermanentIngestionError) as exc_utf8:
        extract_and_clean(bad_utf8, "text/plain", make_settings())
    assert exc_utf8.value.error_code == "INVALID_UTF8"


def test_beat_reaper_task_has_expires_under_interval() -> None:
    entry = celery_app.conf.beat_schedule["reap-stale-ingestion-jobs"]
    schedule = float(entry["schedule"])
    expires = float(entry["options"]["expires"])
    assert 0 < expires < schedule


# ---------------------------------------------------------------------------
# End-to-end worker pipeline integration (never marks document "ready" in 2.3)
# ---------------------------------------------------------------------------


async def test_worker_pipeline_extracts_pdf_and_fails_scanned_pdf(
    client: httpx.AsyncClient,
    settings: Settings,
) -> None:
    reg = await client.post(
        "/api/v1/auth/register",
        json={"email": "extract-e2e@example.com", "password": "StrongPassword123!"},
        headers={"Origin": TEST_ORIGIN},
    )
    assert reg.status_code == 201

    # 1. Valid PDF -> job succeeds, document stays "uploaded" (NOT "ready" in 2.3).
    up_ok = await client.post(
        "/api/v1/documents",
        files={
            "file": ("valid.pdf", _build_minimal_pdf(["Hello extracted PDF"]), "application/pdf")
        },
        headers={"Origin": TEST_ORIGIN},
    )
    assert up_ok.status_code == 201
    doc_ok_id = uuid.UUID(up_ok.json()["id"])
    job_ok_id = uuid.UUID(
        (await client.get(f"/api/v1/documents/{doc_ok_id}/jobs")).json()["items"][0]["id"]
    )

    # 2. Scanned/empty PDF -> fails deterministically with NO_EXTRACTABLE_TEXT, 1 attempt.
    up_scan = await client.post(
        "/api/v1/documents",
        files={"file": ("scan.pdf", _build_minimal_pdf([""]), "application/pdf")},
        headers={"Origin": TEST_ORIGIN},
    )
    assert up_scan.status_code == 201
    doc_scan_id = uuid.UUID(up_scan.json()["id"])
    job_scan_id = uuid.UUID(
        (await client.get(f"/api/v1/documents/{doc_scan_id}/jobs")).json()["items"][0]["id"]
    )

    sync_engine = create_sync_engine(str(settings.database_url), pool_pre_ping=True)
    sync_sf: sessionmaker[Session] = sessionmaker(sync_engine, expire_on_commit=False)
    try:
        assert (
            execute_ingestion_job(
                sync_sf,
                settings,
                job_id=job_ok_id,
                worker_id="w-23",
                dispatch_fn=lambda jid, c: "t",
            )
            == "succeeded"
        )
        assert (
            execute_ingestion_job(
                sync_sf,
                settings,
                job_id=job_scan_id,
                worker_id="w-23",
                dispatch_fn=lambda jid, c: "t",
            )
            == "failed"
        )

        with sync_sf() as s:
            doc_ok = s.execute(select(Document).where(Document.id == doc_ok_id)).scalar_one()
            job_ok = s.execute(
                select(IngestionJob).where(IngestionJob.id == job_ok_id)
            ).scalar_one()
            assert job_ok.status == "succeeded"
            assert job_ok.stage == "completed"
            assert job_ok.extractor_name == "pypdfium2"
            assert job_ok.cleaner_version == CLEANER_VERSION
            assert doc_ok.status == "ready"
            assert doc_ok.active_version == 1

            doc_scan = s.execute(select(Document).where(Document.id == doc_scan_id)).scalar_one()
            job_scan = s.execute(
                select(IngestionJob).where(IngestionJob.id == job_scan_id)
            ).scalar_one()
            assert job_scan.status == "failed"
            assert job_scan.error_code == "NO_EXTRACTABLE_TEXT"
            assert job_scan.attempt_count == 1
            assert doc_scan.status == "failed"
            assert doc_scan.error_message is not None
            assert "No extractable text" in doc_scan.error_message
    finally:
        sync_engine.dispose()
