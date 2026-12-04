"""Opaque keyset cursor pagination helpers for ``(created_at DESC, id DESC)``."""

import base64
import json
import uuid
from datetime import datetime

from app.core.errors import AppError


def encode_cursor(created_at: datetime, row_id: uuid.UUID) -> str:
    payload = json.dumps(
        {"c": created_at.isoformat(), "i": str(row_id)},
        separators=(",", ":"),
    ).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii")


def decode_cursor(cursor: str) -> tuple[datetime, uuid.UUID]:
    try:
        raw = base64.urlsafe_b64decode(cursor.encode("ascii"))
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("cursor must be a JSON object")
        created_at = datetime.fromisoformat(data["c"])
        row_id = uuid.UUID(data["i"])
        return created_at, row_id
    except Exception as exc:
        raise AppError(
            "Invalid pagination cursor",
            code="invalid_cursor",
            status_code=422,
        ) from exc
