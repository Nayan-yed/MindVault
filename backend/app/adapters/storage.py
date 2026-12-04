"""File storage abstraction and local-disk implementation.

Keeping storage behind ``FileStorage`` lets later phases swap local disk for
object storage (S3/R2/GCS) without changing services or routes.
"""

import asyncio
import os
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Protocol


class StoragePathError(ValueError):
    """Raised when a storage key attempts path traversal or escapes the root."""


class FileStorage(Protocol):
    def make_temp_path(self) -> Path: ...

    async def promote_temp_file(self, temp_path: Path, storage_key: str) -> None: ...

    def open_chunks(
        self, storage_key: str, *, chunk_size: int = 65_536
    ) -> AsyncIterator[bytes]: ...

    async def delete(self, storage_key: str) -> None: ...

    async def delete_path(self, path: Path) -> None: ...

    async def exists(self, storage_key: str) -> bool: ...


def generate_storage_key(user_id: uuid.UUID, canonical_extension: str) -> str:
    """Return a server-generated storage key (never derived from user filenames)."""
    return f"{user_id}/{uuid.uuid4().hex}{canonical_extension}"


class LocalFileStorage:
    """Local filesystem implementation rooted at ``root_dir`` with traversal guards."""

    def __init__(self, root_dir: Path) -> None:
        self._root = root_dir.resolve()
        self._tmp_dir = self._root / ".tmp"
        self._root.mkdir(parents=True, exist_ok=True)
        self._tmp_dir.mkdir(parents=True, exist_ok=True)

    @property
    def root_dir(self) -> Path:
        return self._root

    def _resolve(self, storage_key: str) -> Path:
        if (
            not storage_key
            or storage_key.startswith(("/", "\\"))
            or "\\" in storage_key
            or ".." in Path(storage_key).parts
            or ":" in storage_key
        ):
            raise StoragePathError(f"Invalid storage key: {storage_key!r}")

        candidate = (self._root / storage_key).resolve()
        if not candidate.is_relative_to(self._root) or candidate == self._root:
            raise StoragePathError(f"Storage key escapes root directory: {storage_key!r}")
        return candidate

    def make_temp_path(self) -> Path:
        self._tmp_dir.mkdir(parents=True, exist_ok=True)
        return self._tmp_dir / f"{uuid.uuid4().hex}.part"

    async def promote_temp_file(self, temp_path: Path, storage_key: str) -> None:
        dest = self._resolve(storage_key)

        def _move() -> None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(temp_path, dest)

        await asyncio.to_thread(_move)

    async def open_chunks(
        self,
        storage_key: str,
        *,
        chunk_size: int = 65_536,
    ) -> AsyncIterator[bytes]:
        path = self._resolve(storage_key)
        file_obj = await asyncio.to_thread(path.open, "rb")
        try:
            while True:
                chunk = await asyncio.to_thread(file_obj.read, chunk_size)
                if not chunk:
                    break
                yield chunk
        finally:
            await asyncio.to_thread(file_obj.close)

    async def delete(self, storage_key: str) -> None:
        path = self._resolve(storage_key)
        await self.delete_path(path)

    async def delete_path(self, path: Path) -> None:
        def _unlink() -> None:
            path.unlink(missing_ok=True)

        await asyncio.to_thread(_unlink)

    async def exists(self, storage_key: str) -> bool:
        path = self._resolve(storage_key)
        return await asyncio.to_thread(path.is_file)
