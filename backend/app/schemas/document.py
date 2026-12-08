"""Pydantic schemas for document endpoints."""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    original_filename: str
    mime_type: str
    size_bytes: int
    sha256: str
    source_type: str
    status: str
    active_version: int | None
    error_message: str | None = None
    latest_job_status: str | None = None
    latest_job_stage: str | None = None
    latest_job_error_code: str | None = None
    latest_job_error_message: str | None = None
    chunk_count: int = 0
    indexed_chunk_count: int = 0
    is_indexed: bool = False
    created_at: datetime
    updated_at: datetime


class DocumentRenameRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=255)

    @field_validator("title")
    @classmethod
    def _clean_title(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("title must not be blank")
        return stripped


class DocumentListResponse(BaseModel):
    items: list[DocumentResponse]
    next_cursor: str | None
