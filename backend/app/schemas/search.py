"""Pydantic schemas for ``POST /api/v1/search`` (vector and keyword modes).

Note on ``score``:
* In ``vector`` mode, ``score`` is cosine similarity in ``[-1, 1]`` (higher is closer).
* In ``keyword`` mode, ``score`` is PostgreSQL ``ts_rank_cd`` (``>= 0``, higher is better).
* Scores are **not comparable across modes**.
"""

import uuid
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class SearchFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_ids: list[uuid.UUID] | None = Field(default=None, max_length=100)
    collection_id: uuid.UUID | None = None
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _validate_page_range(self) -> "SearchFilters":
        if (
            self.page_start is not None
            and self.page_end is not None
            and self.page_end < self.page_start
        ):
            raise ValueError("page_end must be greater than or equal to page_start")
        return self


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    mode: Literal["vector", "keyword"] = "vector"
    top_k: int = Field(default=10, ge=1, le=50)
    filters: SearchFilters | None = None

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("query must not be blank")
        return stripped


class SearchResultItem(BaseModel):
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_title: str
    page_start: int | None
    page_end: int | None
    char_start: int
    char_end: int
    score: float = Field(
        description=(
            "Cosine similarity in [-1, 1] for vector mode, or PostgreSQL ts_rank_cd (>= 0) "
            "for keyword mode. Scores are NOT comparable across modes."
        )
    )
    snippet: str


class SearchResponse(BaseModel):
    mode: Literal["vector", "keyword"]
    total_returned: int
    items: list[SearchResultItem]
