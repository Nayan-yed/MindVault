"""Content-based file type validation for PDF, DOCX, TXT, MD, and HTML.

Client-supplied ``Content-Type`` headers are ignored. We validate both the file
extension allowlist and the actual file bytes:
* PDF  - starts with ``%PDF-``
* DOCX - valid ZIP archive (``PK\\x03\\x04``) containing ``[Content_Types].xml``
         and ``word/document.xml`` (inspected without extraction)
* TXT / MD / HTML - valid UTF-8 (decoded incrementally so multi-byte characters
                    split across read chunks are accepted) with no NUL bytes
"""

import codecs
import zipfile
from dataclasses import dataclass
from pathlib import Path

from app.core.errors import AppError

_ALLOWED_EXTENSIONS: dict[str, tuple[str, str]] = {
    ".pdf": (".pdf", "application/pdf"),
    ".docx": (
        ".docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ),
    ".txt": (".txt", "text/plain"),
    ".md": (".md", "text/markdown"),
    ".html": (".html", "text/html"),
    ".htm": (".html", "text/html"),
}

_TEXT_EXTENSIONS = frozenset({".txt", ".md", ".html"})


@dataclass(frozen=True)
class ValidatedFormat:
    canonical_extension: str
    mime_type: str


def resolve_allowed_format(filename: str) -> ValidatedFormat:
    ext = Path(filename).suffix.lower()
    match = _ALLOWED_EXTENSIONS.get(ext)
    if match is None:
        raise AppError(
            "Unsupported file type. Allowed formats: PDF, DOCX, TXT, MD, HTML.",
            code="unsupported_file_type",
            status_code=415,
        )
    return ValidatedFormat(canonical_extension=match[0], mime_type=match[1])


class StreamingFileValidator:
    """Incrementally validates file bytes while streaming chunks to disk."""

    def __init__(self, fmt: ValidatedFormat) -> None:
        self._fmt = fmt
        self._header = bytearray()
        self._utf8_decoder = (
            codecs.getincrementaldecoder("utf-8")("strict")
            if fmt.canonical_extension in _TEXT_EXTENSIONS
            else None
        )

    def feed(self, chunk: bytes) -> None:
        if len(self._header) < 8:
            needed = 8 - len(self._header)
            self._header.extend(chunk[:needed])

        if self._utf8_decoder is not None:
            if b"\x00" in chunk:
                raise AppError(
                    "Text file contains binary NUL bytes",
                    code="invalid_file_content",
                    status_code=415,
                )
            try:
                self._utf8_decoder.decode(chunk, final=False)
            except UnicodeDecodeError as exc:
                raise AppError(
                    "Text file is not valid UTF-8",
                    code="invalid_file_content",
                    status_code=415,
                ) from exc

    def finalize(self, file_path: Path) -> None:
        ext = self._fmt.canonical_extension

        if self._utf8_decoder is not None:
            try:
                self._utf8_decoder.decode(b"", final=True)
            except UnicodeDecodeError as exc:
                raise AppError(
                    "Text file contains truncated UTF-8 sequence",
                    code="invalid_file_content",
                    status_code=415,
                ) from exc
            return

        if ext == ".pdf":
            if not bytes(self._header).startswith(b"%PDF-"):
                raise AppError(
                    "File content does not match PDF format",
                    code="invalid_file_content",
                    status_code=415,
                )
            return

        if ext == ".docx":
            if not bytes(self._header).startswith(b"PK\x03\x04"):
                raise AppError(
                    "File content does not match DOCX format",
                    code="invalid_file_content",
                    status_code=415,
                )
            try:
                with zipfile.ZipFile(file_path, "r") as zf:
                    names = set(zf.namelist())
            except zipfile.BadZipFile as exc:
                raise AppError(
                    "File content is not a valid DOCX archive",
                    code="invalid_file_content",
                    status_code=415,
                ) from exc
            if "[Content_Types].xml" not in names or "word/document.xml" not in names:
                raise AppError(
                    "ZIP archive is missing required DOCX entries",
                    code="invalid_file_content",
                    status_code=415,
                )
