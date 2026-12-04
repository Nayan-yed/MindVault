"""Authentication HTTP routes (thin layer delegating to auth_service)."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response, status
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.v1.deps import (
    REFRESH_COOKIE_NAME,
    clear_auth_cookies,
    set_auth_cookies,
)
from app.core.config import Settings
from app.core.errors import error_body
from app.core.rate_limit import InMemoryRateLimiter, resolve_client_ip
from app.db.session import get_db_session
from app.schemas.auth import LoginRequest, RegisterRequest
from app.schemas.user import UserResponse
from app.services.auth_service import (
    RefreshFailedError,
    login_user,
    logout_session,
    refresh_session,
    register_user,
)

router = APIRouter(prefix="/auth", tags=["auth"])


def _rate_limit_response(retry_after: int) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content=error_body("rate_limited", "Too many requests. Please try again later."),
        headers={"Retry-After": str(retry_after)},
    )


@router.post("/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
async def register(
    payload: RegisterRequest,
    request: Request,
    response: Response,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> UserResponse | JSONResponse:
    settings: Settings = request.app.state.settings
    limiter: InMemoryRateLimiter = request.app.state.rate_limiter
    client_ip = resolve_client_ip(request, settings.trusted_proxy_cidrs)

    allowed, retry_after = limiter.check_and_record(
        f"register:ip:{client_ip}",
        limit=settings.register_rate_limit_ip_attempts,
        window_seconds=settings.rate_limit_window_seconds,
    )
    if not allowed:
        return _rate_limit_response(retry_after)

    auth_session = await register_user(
        session,
        settings,
        email=str(payload.email),
        password=payload.password,
        display_name=payload.display_name,
    )
    set_auth_cookies(
        response,
        settings,
        access_token=auth_session.access_token,
        refresh_token=auth_session.refresh_token,
    )
    return UserResponse.model_validate(auth_session.user)


@router.post("/login", response_model=UserResponse)
async def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> UserResponse | JSONResponse:
    settings: Settings = request.app.state.settings
    limiter: InMemoryRateLimiter = request.app.state.rate_limiter
    client_ip = resolve_client_ip(request, settings.trusted_proxy_cidrs)
    normalized_email = str(payload.email).strip().lower()

    ip_ok, ip_retry = limiter.check_and_record(
        f"login:ip:{client_ip}",
        limit=settings.login_rate_limit_ip_attempts,
        window_seconds=settings.rate_limit_window_seconds,
    )
    if not ip_ok:
        return _rate_limit_response(ip_retry)

    email_ok, email_retry = limiter.check_and_record(
        f"login:ip_email:{client_ip}:{normalized_email}",
        limit=settings.login_rate_limit_email_attempts,
        window_seconds=settings.rate_limit_window_seconds,
    )
    if not email_ok:
        return _rate_limit_response(email_retry)

    auth_session = await login_user(
        session,
        settings,
        email=normalized_email,
        password=payload.password,
    )
    set_auth_cookies(
        response,
        settings,
        access_token=auth_session.access_token,
        refresh_token=auth_session.refresh_token,
    )
    return UserResponse.model_validate(auth_session.user)


@router.post("/refresh", response_model=UserResponse)
async def refresh(
    request: Request,
    response: Response,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> UserResponse | JSONResponse:
    settings: Settings = request.app.state.settings
    raw_refresh = request.cookies.get(REFRESH_COOKIE_NAME)
    try:
        auth_session = await refresh_session(session, settings, raw_refresh_token=raw_refresh)
    except RefreshFailedError as exc:
        err_response = JSONResponse(
            status_code=exc.status_code,
            content=error_body(exc.code, exc.message),
        )
        clear_auth_cookies(err_response, settings)
        return err_response

    set_auth_cookies(
        response,
        settings,
        access_token=auth_session.access_token,
        refresh_token=auth_session.refresh_token,
    )
    return UserResponse.model_validate(auth_session.user)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(
    request: Request,
    response: Response,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> Response:
    settings: Settings = request.app.state.settings
    raw_refresh = request.cookies.get(REFRESH_COOKIE_NAME)
    await logout_session(session, raw_refresh_token=raw_refresh)
    clear_auth_cookies(response, settings)
    response.status_code = status.HTTP_204_NO_CONTENT
    return response
