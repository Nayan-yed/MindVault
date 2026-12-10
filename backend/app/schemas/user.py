"""Pydantic schemas for user profile endpoints."""

import json
import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_USER_SETTINGS_BYTES = 16_384  # 16 KiB serialized JSON cap


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    email: str
    display_name: str | None
    is_active: bool
    settings: dict[str, Any]
    created_at: datetime
    updated_at: datetime


class UserUpdateRequest(BaseModel):
    # Reject any unknown fields (e.g. email, is_active, password_hash) with 422.
    model_config = ConfigDict(extra="forbid")

    display_name: str | None = Field(default=None, max_length=120)
    settings: dict[str, Any] | None = None
    llm_cloud_consent: bool | None = None

    @field_validator("display_name")
    @classmethod
    def _clean_display_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("settings")
    @classmethod
    def _validate_settings_size(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        if "llm_cloud_consent" in value and not isinstance(value["llm_cloud_consent"], bool):
            raise ValueError("settings.llm_cloud_consent must be a boolean")
        encoded = json.dumps(value, separators=(",", ":")).encode("utf-8")
        if len(encoded) > MAX_USER_SETTINGS_BYTES:
            raise ValueError(
                f"settings payload exceeds maximum size of {MAX_USER_SETTINGS_BYTES} bytes"
            )
        return value
