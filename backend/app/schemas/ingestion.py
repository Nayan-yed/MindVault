"""Pydantic schemas for ingestion job status endpoints."""

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class IngestionJobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    document_id: uuid.UUID
    version: int
    status: str
    stage: str
    attempt_count: int
    max_attempts: int
    dispatch_count: int
    continuation_count: int = 0
    embedded_chunks: int = 0
    total_chunks: int | None = None
    last_dispatched_at: datetime | None
    error_code: str | None
    error_message: str | None
    extractor_name: str | None = None
    extractor_version: str | None = None
    cleaner_version: str | None = None
    embedding_model: str | None = None
    started_at: datetime | None
    finished_at: datetime | None
    created_at: datetime
    updated_at: datetime


class IngestionJobListResponse(BaseModel):
    items: list[IngestionJobResponse]


class ChunkResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    document_id: uuid.UUID
    version: int
    chunk_index: int
    content: str
    token_count: int
    char_start: int
    char_end: int
    page_start: int | None
    page_end: int | None
    section_path: list[str]
    created_at: datetime


class ChunkListResponse(BaseModel):
    items: list[ChunkResponse]
    total: int
    version: int | None = None
    active_version: int | None
    extractor_name: str | None = None
    extractor_version: str | None = None
    cleaner_version: str | None = None
