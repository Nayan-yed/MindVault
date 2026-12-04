"""Authentication business logic (register, login, refresh rotation, logout).

Concurrency & security notes:
* ``refresh_session`` and ``logout_session`` lock the token's ``User`` row
  ``FOR UPDATE`` before re-reading the ``RefreshToken`` row under that lock.
  Locking only the presented token row is NOT sufficient: an attacker replaying
  an old rotated token T1 while the legitimate user concurrently rotates T2 in
  the same family would lock different rows, allowing T3 to be inserted after
  the family revocation ran. Locking the user row serializes all token
  operations for that user so no token in a compromised family can survive.
* Strict reuse detection is always enabled: two concurrent refreshes of the
  exact same token will cause the second request to revoke the entire family
  (including the winner's newly issued token). The Milestone 1.5 frontend MUST
  coordinate refreshes so only one refresh runs at a time, including across
  browser tabs (e.g. via Web Locks API or BroadcastChannel).
* Registration returns ``409 Conflict`` on duplicate email, which intentionally
  trades email-existence privacy on sign-up for clear UX. Login never reveals
  whether an email exists or is inactive, including through timing.
"""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.errors import AppError
from app.core.security import (
    create_access_token,
    generate_refresh_token,
    hash_password,
    hash_refresh_token,
    verify_dummy_password,
    verify_password,
)
from app.models.refresh_token import RefreshToken
from app.models.user import User


@dataclass(frozen=True)
class AuthSession:
    user: User
    access_token: str
    refresh_token: str


class RefreshFailedError(AppError):
    """Raised when refresh fails; route clears cookies before returning 401."""

    status_code = 401
    code = "invalid_refresh_token"


async def _issue_session(
    session: AsyncSession,
    settings: Settings,
    user: User,
    *,
    family_id: uuid.UUID | None = None,
    now: datetime | None = None,
) -> tuple[AuthSession, RefreshToken]:
    issued_at = now or datetime.now(UTC)
    raw_refresh = generate_refresh_token()
    refresh_row = RefreshToken(
        user_id=user.id,
        family_id=family_id or uuid.uuid4(),
        token_hash=hash_refresh_token(raw_refresh),
        created_at=issued_at,
        expires_at=issued_at + timedelta(days=settings.refresh_token_ttl_days),
    )
    session.add(refresh_row)
    await session.flush()

    access_token = create_access_token(user.id, settings, now=issued_at)
    return (
        AuthSession(user=user, access_token=access_token, refresh_token=raw_refresh),
        refresh_row,
    )


async def register_user(
    session: AsyncSession,
    settings: Settings,
    *,
    email: str,
    password: str,
    display_name: str | None,
) -> AuthSession:
    normalized_email = email.strip().lower()
    password_hash = await hash_password(password)

    user = User(
        email=normalized_email,
        password_hash=password_hash,
        display_name=display_name,
    )
    session.add(user)
    try:
        await session.flush()
    except IntegrityError as exc:
        await session.rollback()
        # Note: 409 reveals that an email is already registered (UX trade-off).
        raise AppError(
            "An account with this email already exists",
            code="email_already_exists",
            status_code=409,
        ) from exc

    auth_session, _ = await _issue_session(session, settings, user)
    await session.commit()
    await session.refresh(user)
    return auth_session


async def login_user(
    session: AsyncSession,
    settings: Settings,
    *,
    email: str,
    password: str,
) -> AuthSession:
    normalized_email = email.strip().lower()
    user = (
        await session.execute(select(User).where(func.lower(User.email) == normalized_email))
    ).scalar_one_or_none()

    if user is None:
        # Equalize timing with a real Argon2id verification against a dummy hash.
        await verify_dummy_password(password)
        raise AppError("Invalid email or password", code="invalid_credentials", status_code=401)

    password_ok = await verify_password(user.password_hash, password)
    if not password_ok or not user.is_active:
        raise AppError("Invalid email or password", code="invalid_credentials", status_code=401)

    auth_session, _ = await _issue_session(session, settings, user)
    await session.commit()
    return auth_session


async def _revoke_family(
    session: AsyncSession,
    family_id: uuid.UUID,
    now: datetime,
) -> None:
    await session.execute(
        update(RefreshToken)
        .where(RefreshToken.family_id == family_id, RefreshToken.revoked_at.is_(None))
        .values(revoked_at=now)
    )


async def refresh_session(
    session: AsyncSession,
    settings: Settings,
    *,
    raw_refresh_token: str | None,
) -> AuthSession:
    if not raw_refresh_token:
        raise RefreshFailedError("Missing refresh token")

    token_hash = hash_refresh_token(raw_refresh_token)

    # Step 1: Find the token's owner (unlocked) so we know which User row to lock.
    user_id = (
        await session.execute(
            select(RefreshToken.user_id).where(RefreshToken.token_hash == token_hash)
        )
    ).scalar_one_or_none()
    if user_id is None:
        raise RefreshFailedError("Invalid refresh token")

    # Step 2: Lock the User row FOR UPDATE to serialize all refresh/logout
    # operations for this user across concurrent DB connections.
    user = (
        await session.execute(select(User).where(User.id == user_id).with_for_update())
    ).scalar_one_or_none()
    if user is None:
        raise RefreshFailedError("Invalid refresh token")

    # Step 3: Re-read the token row under the lock (populate_existing avoids stale cache).
    token = (
        await session.execute(
            select(RefreshToken)
            .where(RefreshToken.token_hash == token_hash)
            .execution_options(populate_existing=True)
        )
    ).scalar_one_or_none()
    if token is None:
        raise RefreshFailedError("Invalid refresh token")

    now = datetime.now(UTC)

    # Step 4: Strict reuse detection — revoke the ENTIRE family and COMMIT before
    # returning 401 so the revocation is never rolled back.
    if token.revoked_at is not None:
        await _revoke_family(session, token.family_id, now)
        await session.commit()
        raise RefreshFailedError("Refresh token reuse detected", code="token_reused")

    # Step 5: Reject inactive users or expired tokens (commit revocation cleanly).
    if not user.is_active or token.expires_at <= now:
        await _revoke_family(session, token.family_id, now)
        await session.commit()
        raise RefreshFailedError("Refresh token expired or account inactive")

    # Step 6: Rotate — issue replacement token in the same family and revoke old token.
    auth_session, new_row = await _issue_session(
        session,
        settings,
        user,
        family_id=token.family_id,
        now=now,
    )
    token.revoked_at = now
    token.replaced_by_id = new_row.id
    await session.commit()
    return auth_session


async def logout_session(
    session: AsyncSession,
    *,
    raw_refresh_token: str | None,
) -> None:
    """Revoke the refresh token's family under the user-row lock if present.

    Note on stateless access tokens: an already-issued access JWT remains
    cryptographically valid until its 15-minute ``exp`` if copied before logout,
    unless the user is deactivated (``is_active = false``), which is rejected
    immediately on every authenticated request.
    """
    if not raw_refresh_token:
        return

    token_hash = hash_refresh_token(raw_refresh_token)
    user_id = (
        await session.execute(
            select(RefreshToken.user_id).where(RefreshToken.token_hash == token_hash)
        )
    ).scalar_one_or_none()
    if user_id is None:
        return

    user = (
        await session.execute(select(User).where(User.id == user_id).with_for_update())
    ).scalar_one_or_none()
    if user is None:
        return

    token = (
        await session.execute(
            select(RefreshToken)
            .where(RefreshToken.token_hash == token_hash)
            .execution_options(populate_existing=True)
        )
    ).scalar_one_or_none()
    if token is None:
        return

    await _revoke_family(session, token.family_id, datetime.now(UTC))
    await session.commit()
