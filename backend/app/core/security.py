"""Cryptographic primitives: Argon2id password hashing, HS256 JWTs, and refresh tokens."""

import asyncio
import hashlib
import secrets
import uuid
from datetime import UTC, datetime, timedelta

import jwt
from argon2 import PasswordHasher, Type
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from app.core.config import Settings

# Argon2id with library-recommended OWASP-compliant defaults (64 MiB, 3 iterations, 4 lanes).
_password_hasher = PasswordHasher(type=Type.ID)

# Computed once at startup so login can run a real Argon2id verification even when
# an email does not exist, eliminating the timing difference between unknown emails
# and wrong passwords.
_DUMMY_PASSWORD_HASH: str = _password_hasher.hash("mindvault-dummy-password-for-timing")


class InvalidTokenError(Exception):
    """Raised when a JWT is malformed, expired, wrong-typed, or has a bad signature."""


def _hash_password_sync(password: str) -> str:
    return _password_hasher.hash(password)


def _verify_password_sync(password_hash: str, password: str) -> bool:
    try:
        return _password_hasher.verify(password_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


async def hash_password(password: str) -> str:
    """Hash a password with Argon2id in a worker thread (never block the event loop)."""
    return await asyncio.to_thread(_hash_password_sync, password)


async def verify_password(password_hash: str, password: str) -> bool:
    """Verify a password against an Argon2id hash in a worker thread."""
    return await asyncio.to_thread(_verify_password_sync, password_hash, password)


async def verify_dummy_password(password: str) -> None:
    """Run Argon2id verification against a dummy hash to equalize unknown-email timing."""
    await asyncio.to_thread(_verify_password_sync, _DUMMY_PASSWORD_HASH, password)


def create_access_token(
    user_id: uuid.UUID,
    settings: Settings,
    *,
    now: datetime | None = None,
) -> str:
    """Mint a short-lived (15 min) access JWT with a pinned HS256 algorithm."""
    issued_at = now or datetime.now(UTC)
    expires_at = issued_at + timedelta(minutes=settings.access_token_ttl_minutes)
    payload = {
        "sub": str(user_id),
        "iat": int(issued_at.timestamp()),
        "exp": int(expires_at.timestamp()),
        "iss": settings.jwt_issuer,
        "type": "access",
    }
    return jwt.encode(
        payload,
        settings.jwt_secret.get_secret_value(),
        algorithm=settings.jwt_algorithm,
    )


def decode_access_token(token: str, settings: Settings) -> uuid.UUID:
    """Decode and strictly validate an access JWT, returning the user UUID."""
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[settings.jwt_algorithm],
            issuer=settings.jwt_issuer,
            options={"require": ["exp", "iat", "sub", "iss", "type"]},
        )
    except jwt.PyJWTError as exc:
        raise InvalidTokenError("Invalid or expired access token") from exc

    if payload.get("type") != "access":
        raise InvalidTokenError("Unexpected token type")

    sub = payload.get("sub")
    if not isinstance(sub, str):
        raise InvalidTokenError("Missing subject claim")
    try:
        return uuid.UUID(sub)
    except ValueError as exc:
        raise InvalidTokenError("Invalid subject UUID") from exc


def generate_refresh_token() -> str:
    """Generate a 256-bit cryptographically random opaque refresh token."""
    return secrets.token_urlsafe(32)


def hash_refresh_token(raw_token: str) -> str:
    """Return the 64-char lowercase SHA-256 hex digest stored in refresh_tokens.token_hash."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
