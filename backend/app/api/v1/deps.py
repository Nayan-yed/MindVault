"""Shared v1 FastAPI dependencies and auth cookie helpers."""

from typing import Annotated

from fastapi import Depends, Request, Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.errors import AppError
from app.core.security import InvalidTokenError, decode_access_token
from app.db.session import get_db_session
from app.models.user import User

ACCESS_COOKIE_NAME = "mv_access"
REFRESH_COOKIE_NAME = "mv_refresh"
ACCESS_COOKIE_PATH = "/api"
REFRESH_COOKIE_PATH = "/api/v1/auth"


def set_auth_cookies(
    response: Response,
    settings: Settings,
    *,
    access_token: str,
    refresh_token: str,
) -> None:
    response.set_cookie(
        key=ACCESS_COOKIE_NAME,
        value=access_token,
        max_age=settings.access_token_ttl_minutes * 60,
        path=ACCESS_COOKIE_PATH,
        httponly=True,
        samesite="lax",
        secure=settings.cookie_secure,
    )
    response.set_cookie(
        key=REFRESH_COOKIE_NAME,
        value=refresh_token,
        max_age=settings.refresh_token_ttl_days * 24 * 60 * 60,
        path=REFRESH_COOKIE_PATH,
        httponly=True,
        samesite="lax",
        secure=settings.cookie_secure,
    )


def clear_auth_cookies(response: Response, settings: Settings) -> None:
    response.delete_cookie(
        key=ACCESS_COOKIE_NAME,
        path=ACCESS_COOKIE_PATH,
        httponly=True,
        samesite="lax",
        secure=settings.cookie_secure,
    )
    response.delete_cookie(
        key=REFRESH_COOKIE_NAME,
        path=REFRESH_COOKIE_PATH,
        httponly=True,
        samesite="lax",
        secure=settings.cookie_secure,
    )


async def get_current_user(
    request: Request,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> User:
    settings: Settings = request.app.state.settings
    raw_access = request.cookies.get(ACCESS_COOKIE_NAME)
    if not raw_access:
        raise AppError("Authentication required", code="unauthorized", status_code=401)

    try:
        user_id = decode_access_token(raw_access, settings)
    except InvalidTokenError as exc:
        raise AppError(
            "Invalid or expired access token", code="unauthorized", status_code=401
        ) from exc

    user = (await session.execute(select(User).where(User.id == user_id))).scalar_one_or_none()
    if user is None or not user.is_active:
        raise AppError("Authentication required", code="unauthorized", status_code=401)

    return user


async def get_current_user_detached(request: Request) -> User:
    """Authenticate the caller using a short-lived DB session that closes immediately.

    Use this on routes that perform slow external I/O (e.g. LLM calls) so no DB
    connection or transaction is held open across the external call.
    """
    session_factory: async_sessionmaker[AsyncSession] = request.app.state.session_factory
    async with session_factory() as session:
        return await get_current_user(request, session)
