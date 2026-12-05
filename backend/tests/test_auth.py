"""Authentication, authorization, concurrency, Origin, and rate-limit tests."""

import asyncio
import contextlib
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import jwt
import pytest
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker
from starlette.requests import Request

from app.api.v1.deps import ACCESS_COOKIE_NAME, REFRESH_COOKIE_NAME
from app.core.config import Settings
from app.core.rate_limit import InMemoryRateLimiter, resolve_client_ip
from app.core.security import create_access_token
from app.db.session import create_session_factory
from app.main import create_app
from app.models.refresh_token import RefreshToken
from app.models.user import User
from app.services import auth_service
from tests.conftest import TEST_ORIGIN, make_settings

ORIGIN_HEADERS = {"Origin": TEST_ORIGIN}
STRONG_PASSWORD = "Correct-Horse-Battery-Staple-2026!"


def _cookie_header(name: str, value: str) -> dict[str, str]:
    return {"Cookie": f"{name}={value}"}


def _extract_set_cookies(response: httpx.Response) -> dict[str, str]:
    """Return cookie_name -> raw Set-Cookie header string."""
    cookies: dict[str, str] = {}
    for header in response.headers.get_list("set-cookie"):
        name = header.split("=", 1)[0].strip()
        cookies[name] = header
    return cookies


def test_jwt_secret_is_required_and_cookie_secure_defaults_true(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert Settings.model_fields["cookie_secure"].default is True

    monkeypatch.delenv("MINDVAULT_JWT_SECRET", raising=False)
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            database_url="postgresql+psycopg://u:p@localhost:5433/mindvault_test",
        )
    with pytest.raises(ValidationError, match="32"):
        make_settings(jwt_secret="too-short")
    with pytest.raises(ValidationError, match="32"):
        make_settings(jwt_secret="")


async def test_register_me_patch_logout_and_cookie_attributes(
    client: httpx.AsyncClient,
    db_engine: AsyncEngine,
) -> None:
    # Register with mixed-case and padded email -> normalized to lowercase.
    reg = await client.post(
        "/api/v1/auth/register",
        headers=ORIGIN_HEADERS,
        json={
            "email": "  Alice@Example.com  ",
            "password": STRONG_PASSWORD,
            "display_name": "  Alice  ",
        },
    )
    assert reg.status_code == 201, reg.text
    body = reg.json()
    assert body["email"] == "alice@example.com"
    assert body["display_name"] == "Alice"
    assert body["is_active"] is True
    assert body["settings"] == {}
    assert "password_hash" not in body

    # Verify cookie attributes: HttpOnly, SameSite=lax, refresh scoped to /api/v1/auth.
    set_cookies = _extract_set_cookies(reg)
    assert ACCESS_COOKIE_NAME in set_cookies
    assert REFRESH_COOKIE_NAME in set_cookies
    assert "httponly" in set_cookies[ACCESS_COOKIE_NAME].lower()
    assert "samesite=lax" in set_cookies[ACCESS_COOKIE_NAME].lower()
    assert "path=/api;" in set_cookies[ACCESS_COOKIE_NAME].lower()
    assert "httponly" in set_cookies[REFRESH_COOKIE_NAME].lower()
    assert "samesite=lax" in set_cookies[REFRESH_COOKIE_NAME].lower()
    assert "path=/api/v1/auth" in set_cookies[REFRESH_COOKIE_NAME].lower()

    # Password stored as Argon2id hash.
    session_factory: async_sessionmaker[AsyncSession] = create_session_factory(db_engine)
    async with session_factory() as session:
        user = (
            await session.execute(select(User).where(User.email == "alice@example.com"))
        ).scalar_one()
        assert user.password_hash.startswith("$argon2id$")

    # Duplicate email (different casing) returns 409.
    dup = await client.post(
        "/api/v1/auth/register",
        headers=ORIGIN_HEADERS,
        json={"email": "ALICE@example.com", "password": STRONG_PASSWORD},
    )
    assert dup.status_code == 409

    # GET /users/me succeeds with access cookie.
    me = await client.get("/api/v1/users/me")
    assert me.status_code == 200
    assert me.json()["email"] == "alice@example.com"

    # PATCH /users/me updates display_name and settings.
    patched = await client.patch(
        "/api/v1/users/me",
        headers=ORIGIN_HEADERS,
        json={"display_name": "Alice Smith", "settings": {"theme": "dark"}},
    )
    assert patched.status_code == 200
    assert patched.json()["display_name"] == "Alice Smith"
    assert patched.json()["settings"] == {"theme": "dark"}

    # PATCH /users/me rejects unknown fields (extra="forbid").
    bad_field = await client.patch(
        "/api/v1/users/me",
        headers=ORIGIN_HEADERS,
        json={"is_active": False},
    )
    assert bad_field.status_code == 422

    # PATCH /users/me rejects oversized settings (> 16 KiB).
    huge_settings = await client.patch(
        "/api/v1/users/me",
        headers=ORIGIN_HEADERS,
        json={"settings": {"blob": "x" * 20_000}},
    )
    assert huge_settings.status_code == 422

    # Save the refresh token before logout so we can verify revocation.
    old_refresh = reg.cookies[REFRESH_COOKIE_NAME]

    # Logout clears cookies and revokes refresh family.
    out = await client.post("/api/v1/auth/logout", headers=ORIGIN_HEADERS)
    assert out.status_code == 204
    assert (await client.get("/api/v1/users/me")).status_code == 401

    # Replaying the logged-out refresh token fails with 401.
    after_logout = await client.post(
        "/api/v1/auth/refresh",
        headers={**ORIGIN_HEADERS, **_cookie_header(REFRESH_COOKIE_NAME, old_refresh)},
    )
    assert after_logout.status_code == 401


async def test_login_wrong_password_unknown_email_timing_and_inactive_user(
    client: httpx.AsyncClient,
    db_engine: AsyncEngine,
) -> None:
    reg = await client.post(
        "/api/v1/auth/register",
        headers=ORIGIN_HEADERS,
        json={"email": "bob@example.com", "password": STRONG_PASSWORD},
    )
    assert reg.status_code == 201
    access_cookie = reg.cookies[ACCESS_COOKIE_NAME]
    refresh_cookie = reg.cookies[REFRESH_COOKIE_NAME]

    # Wrong password -> 401.
    wrong_pw = await client.post(
        "/api/v1/auth/login",
        headers=ORIGIN_HEADERS,
        json={"email": "BOB@Example.com", "password": "wrong-password-1234"},
    )
    assert wrong_pw.status_code == 401

    # Unknown email -> identical 401 message AND calls verify_dummy_password.
    with patch(
        "app.services.auth_service.verify_dummy_password", new_callable=AsyncMock
    ) as mock_dummy:
        unknown = await client.post(
            "/api/v1/auth/login",
            headers=ORIGIN_HEADERS,
            json={"email": "nobody@example.com", "password": "wrong-password-1234"},
        )
    assert unknown.status_code == 401
    assert unknown.json()["error"]["message"] == wrong_pw.json()["error"]["message"]
    mock_dummy.assert_awaited_once()

    # Deactivate user in DB -> login, /users/me, and /refresh must all fail with 401.
    session_factory = create_session_factory(db_engine)
    async with session_factory() as session:
        user = (
            await session.execute(select(User).where(User.email == "bob@example.com"))
        ).scalar_one()
        user.is_active = False
        await session.commit()

    inactive_login = await client.post(
        "/api/v1/auth/login",
        headers=ORIGIN_HEADERS,
        json={"email": "bob@example.com", "password": STRONG_PASSWORD},
    )
    assert inactive_login.status_code == 401
    assert inactive_login.json()["error"]["message"] == wrong_pw.json()["error"]["message"]

    client.cookies.clear()
    inactive_me = await client.get(
        "/api/v1/users/me",
        headers=_cookie_header(ACCESS_COOKIE_NAME, access_cookie),
    )
    assert inactive_me.status_code == 401

    inactive_refresh = await client.post(
        "/api/v1/auth/refresh",
        headers={**ORIGIN_HEADERS, **_cookie_header(REFRESH_COOKIE_NAME, refresh_cookie)},
    )
    assert inactive_refresh.status_code == 401


async def test_jwt_rejects_expired_missing_claims_and_wrong_type(
    client: httpx.AsyncClient,
    settings: Settings,
) -> None:
    reg = await client.post(
        "/api/v1/auth/register",
        headers=ORIGIN_HEADERS,
        json={"email": "jwt@example.com", "password": STRONG_PASSWORD},
    )
    assert reg.status_code == 201
    user_id = uuid.UUID(reg.json()["id"])
    secret = settings.jwt_secret.get_secret_value()
    client.cookies.clear()

    # Expired access token -> 401.
    expired = create_access_token(
        user_id,
        settings,
        now=datetime.now(UTC) - timedelta(minutes=20),
    )
    assert (
        await client.get("/api/v1/users/me", headers=_cookie_header(ACCESS_COOKIE_NAME, expired))
    ).status_code == 401

    # Missing `iat` claim -> 401.
    no_iat = jwt.encode(
        {
            "sub": str(user_id),
            "exp": int((datetime.now(UTC) + timedelta(minutes=10)).timestamp()),
            "iss": settings.jwt_issuer,
            "type": "access",
        },
        secret,
        algorithm="HS256",
    )
    assert (
        await client.get("/api/v1/users/me", headers=_cookie_header(ACCESS_COOKIE_NAME, no_iat))
    ).status_code == 401

    # Wrong `iss` claim -> 401.
    wrong_iss = jwt.encode(
        {
            "sub": str(user_id),
            "iat": int(datetime.now(UTC).timestamp()),
            "exp": int((datetime.now(UTC) + timedelta(minutes=10)).timestamp()),
            "iss": "other-issuer",
            "type": "access",
        },
        secret,
        algorithm="HS256",
    )
    assert (
        await client.get("/api/v1/users/me", headers=_cookie_header(ACCESS_COOKIE_NAME, wrong_iss))
    ).status_code == 401

    # Wrong `type` claim -> 401.
    wrong_type = jwt.encode(
        {
            "sub": str(user_id),
            "iat": int(datetime.now(UTC).timestamp()),
            "exp": int((datetime.now(UTC) + timedelta(minutes=10)).timestamp()),
            "iss": settings.jwt_issuer,
            "type": "refresh",
        },
        secret,
        algorithm="HS256",
    )
    assert (
        await client.get("/api/v1/users/me", headers=_cookie_header(ACCESS_COOKIE_NAME, wrong_type))
    ).status_code == 401


async def test_refresh_rotation_and_reuse_commits_family_revocation(
    client: httpx.AsyncClient,
    db_engine: AsyncEngine,
) -> None:
    reg = await client.post(
        "/api/v1/auth/register",
        headers=ORIGIN_HEADERS,
        json={"email": "reuse@example.com", "password": STRONG_PASSWORD},
    )
    assert reg.status_code == 201
    token_1 = reg.cookies[REFRESH_COOKIE_NAME]
    client.cookies.clear()

    # Rotate T1 -> T2.
    rot = await client.post(
        "/api/v1/auth/refresh",
        headers={**ORIGIN_HEADERS, **_cookie_header(REFRESH_COOKIE_NAME, token_1)},
    )
    assert rot.status_code == 200
    token_2 = rot.cookies[REFRESH_COOKIE_NAME]
    assert token_2 != token_1
    client.cookies.clear()

    # Reuse T1 -> must return 401 AND commit revocation of the entire family (including T2).
    reused = await client.post(
        "/api/v1/auth/refresh",
        headers={**ORIGIN_HEADERS, **_cookie_header(REFRESH_COOKIE_NAME, token_1)},
    )
    assert reused.status_code == 401
    assert reused.json()["error"]["code"] == "token_reused"

    # Verify in a fresh DB session that zero active tokens remain in this family.
    session_factory = create_session_factory(db_engine)
    async with session_factory() as session:
        rows = (await session.execute(select(RefreshToken))).scalars().all()
        assert len(rows) == 2
        assert all(row.revoked_at is not None for row in rows)

    # T2 must now also be rejected.
    client.cookies.clear()
    t2_after = await client.post(
        "/api/v1/auth/refresh",
        headers={**ORIGIN_HEADERS, **_cookie_header(REFRESH_COOKIE_NAME, token_2)},
    )
    assert t2_after.status_code == 401


async def test_concurrent_same_token_refresh_revokes_winner(
    settings: Settings,
    db_engine: AsyncEngine,
    clean_db: None,
) -> None:
    """Two simultaneous refreshes of T1 over separate DB connections:
    one wins (200 -> T2), one detects reuse (401), and T2 ends up revoked.
    """
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with (
            httpx.AsyncClient(transport=transport, base_url="http://testserver") as c1,
            httpx.AsyncClient(transport=transport, base_url="http://testserver") as c2,
        ):
            reg = await c1.post(
                "/api/v1/auth/register",
                headers=ORIGIN_HEADERS,
                json={"email": "same-race@example.com", "password": STRONG_PASSWORD},
            )
            assert reg.status_code == 201
            token_1 = reg.cookies[REFRESH_COOKIE_NAME]
            c1.cookies.clear()

            r1, r2 = await asyncio.gather(
                c1.post(
                    "/api/v1/auth/refresh",
                    headers={**ORIGIN_HEADERS, **_cookie_header(REFRESH_COOKIE_NAME, token_1)},
                ),
                c2.post(
                    "/api/v1/auth/refresh",
                    headers={**ORIGIN_HEADERS, **_cookie_header(REFRESH_COOKIE_NAME, token_1)},
                ),
            )

            statuses = sorted([r1.status_code, r2.status_code])
            assert statuses == [200, 401]

            winner = r1 if r1.status_code == 200 else r2
            winner_token = winner.cookies[REFRESH_COOKIE_NAME]

            # Winner's new token must ALSO be revoked because the second request saw reuse.
            session_factory = create_session_factory(db_engine)
            async with session_factory() as session:
                rows = (await session.execute(select(RefreshToken))).scalars().all()
                assert len(rows) == 2
                assert all(row.revoked_at is not None for row in rows)

            # Attempting to use the winner's new token must fail with 401.
            c1.cookies.clear()
            retry_winner = await c1.post(
                "/api/v1/auth/refresh",
                headers={**ORIGIN_HEADERS, **_cookie_header(REFRESH_COOKIE_NAME, winner_token)},
            )
            assert retry_winner.status_code == 401


async def test_concurrent_old_token_replay_vs_current_token_refresh(
    settings: Settings,
    db_engine: AsyncEngine,
    clean_db: None,
) -> None:
    """Replay old rotated token T1 concurrently while refreshing current token T2
    over separate real DB connections.

    A small delay inside ``_issue_session`` widens the window between T2's check
    and T3's INSERT so that without the User-row ``FOR UPDATE`` lock, T1's family
    revocation finishes before T3 is inserted and T3 survives unrevoked. With the
    User-row lock, PostgreSQL serializes both requests and ZERO tokens survive.
    """
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with (
            httpx.AsyncClient(transport=transport, base_url="http://testserver") as c1,
            httpx.AsyncClient(transport=transport, base_url="http://testserver") as c2,
        ):
            reg = await c1.post(
                "/api/v1/auth/register",
                headers=ORIGIN_HEADERS,
                json={"email": "family-race@example.com", "password": STRONG_PASSWORD},
            )
            assert reg.status_code == 201
            token_1 = reg.cookies[REFRESH_COOKIE_NAME]
            c1.cookies.clear()

            rot = await c1.post(
                "/api/v1/auth/refresh",
                headers={**ORIGIN_HEADERS, **_cookie_header(REFRESH_COOKIE_NAME, token_1)},
            )
            assert rot.status_code == 200
            token_2 = rot.cookies[REFRESH_COOKIE_NAME]
            c1.cookies.clear()

            real_issue = auth_service._issue_session
            entered_issue = asyncio.Event()
            replay_finished = asyncio.Event()

            async def delayed_issue(*args: Any, **kwargs: Any) -> Any:
                entered_issue.set()
                # Wait up to 300ms for the concurrent replay to finish. Without the
                # User-row FOR UPDATE lock, the replay completes and commits family
                # revocation during this wait, and then this INSERT creates a
                # surviving unrevoked token. With the User-row lock, Postgres blocks
                # the replay until this transaction commits, so the wait times out
                # cleanly and the replay then revokes the newly inserted token too.
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(replay_finished.wait(), timeout=0.3)
                return await real_issue(*args, **kwargs)

            async def replay_t1_after_t2_starts() -> httpx.Response:
                await entered_issue.wait()
                try:
                    return await c1.post(
                        "/api/v1/auth/refresh",
                        headers={**ORIGIN_HEADERS, **_cookie_header(REFRESH_COOKIE_NAME, token_1)},
                    )
                finally:
                    replay_finished.set()

            with patch.object(auth_service, "_issue_session", side_effect=delayed_issue):
                current_resp, replay_resp = await asyncio.gather(
                    c2.post(
                        "/api/v1/auth/refresh",
                        headers={**ORIGIN_HEADERS, **_cookie_header(REFRESH_COOKIE_NAME, token_2)},
                    ),
                    replay_t1_after_t2_starts(),
                )

            assert replay_resp.status_code == 401
            assert current_resp.status_code in (200, 401)

            # ZERO active tokens may survive in the family.
            session_factory = create_session_factory(db_engine)
            async with session_factory() as session:
                rows = (await session.execute(select(RefreshToken))).scalars().all()
                assert all(row.revoked_at is not None for row in rows)

            # If current_resp returned 200 with T3 before replay_resp revoked the family,
            # T3 must still be rejected now.
            if current_resp.status_code == 200:
                token_3 = current_resp.cookies[REFRESH_COOKIE_NAME]
                c2.cookies.clear()
                t3_check = await c2.post(
                    "/api/v1/auth/refresh",
                    headers={**ORIGIN_HEADERS, **_cookie_header(REFRESH_COOKIE_NAME, token_3)},
                )
                assert t3_check.status_code == 401


async def test_origin_check_blocks_bad_or_missing_origin(client: httpx.AsyncClient) -> None:
    bad = await client.post(
        "/api/v1/auth/login",
        headers={"Origin": "https://evil.example"},
        json={"email": "a@example.com", "password": STRONG_PASSWORD},
    )
    assert bad.status_code == 403
    assert bad.json()["error"]["code"] == "forbidden_origin"
    assert "X-Request-ID" in bad.headers

    missing = await client.post(
        "/api/v1/auth/login",
        json={"email": "a@example.com", "password": STRONG_PASSWORD},
    )
    assert missing.status_code == 403

    # Safe GET without Origin still passes.
    assert (await client.get("/api/v1/health/live")).status_code == 200


async def test_rate_limiting_login_register_and_xff_protection(
    test_database_url: str,
    clean_db: None,
) -> None:
    settings = make_settings(
        database_url=test_database_url,
        login_rate_limit_email_attempts=2,
        login_rate_limit_ip_attempts=10,
        register_rate_limit_ip_attempts=2,
        rate_limit_window_seconds=60,
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # Spoofing X-Forwarded-For must NOT bypass login rate limiting when
            # trusted_proxy_cidrs is empty.
            for attempt in range(2):
                resp = await client.post(
                    "/api/v1/auth/login",
                    headers={**ORIGIN_HEADERS, "X-Forwarded-For": f"203.0.113.{attempt + 1}"},
                    json={"email": "victim@example.com", "password": "wrong-password-1234"},
                )
                assert resp.status_code == 401

            blocked = await client.post(
                "/api/v1/auth/login",
                headers={**ORIGIN_HEADERS, "X-Forwarded-For": "203.0.113.99"},
                json={"email": "VICTIM@example.com", "password": "wrong-password-1234"},
            )
            assert blocked.status_code == 429
            assert int(blocked.headers["Retry-After"]) >= 1

            # A different email from the same IP is NOT blocked by the per-email bucket.
            other = await client.post(
                "/api/v1/auth/login",
                headers=ORIGIN_HEADERS,
                json={"email": "other@example.com", "password": "wrong-password-1234"},
            )
            assert other.status_code == 401

            # Registration is also rate-limited.
            for i in range(2):
                reg = await client.post(
                    "/api/v1/auth/register",
                    headers=ORIGIN_HEADERS,
                    json={"email": f"reg{i}@example.com", "password": STRONG_PASSWORD},
                )
                assert reg.status_code == 201
            reg_blocked = await client.post(
                "/api/v1/auth/register",
                headers=ORIGIN_HEADERS,
                json={"email": "reg2@example.com", "password": STRONG_PASSWORD},
            )
            assert reg_blocked.status_code == 429


def test_rate_limiter_bounds_memory_and_evicts_expired_keys() -> None:
    limiter = InMemoryRateLimiter(max_keys=3)
    assert limiter.check_and_record("k1", limit=5, window_seconds=10, now=0.0)[0] is True
    assert limiter.check_and_record("k2", limit=5, window_seconds=10, now=1.0)[0] is True
    assert limiter.check_and_record("k3", limit=5, window_seconds=10, now=2.0)[0] is True
    assert limiter.check_and_record("k4", limit=5, window_seconds=10, now=3.0)[0] is True
    # Bounded to max_keys=3 (oldest key k1 evicted).
    assert len(limiter._buckets) <= 3
    # After window expires, old keys are evicted cleanly.
    assert limiter.check_and_record("k5", limit=5, window_seconds=10, now=20.0)[0] is True
    assert list(limiter._buckets.keys()) == ["k5"]


def test_resolve_client_ip_ignores_xff_unless_peer_is_trusted() -> None:
    def _make_request(peer_ip: str, xff: str | None = None) -> Request:
        headers = [(b"x-forwarded-for", xff.encode())] if xff else []
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/api/v1/auth/login",
            "headers": headers,
            "client": (peer_ip, 12345),
        }
        return Request(scope)

    # Empty trusted_proxy_cidrs -> always ignore XFF.
    req = _make_request("172.18.0.5", "198.51.100.1, 203.0.113.9")
    assert resolve_client_ip(req, []) == "172.18.0.5"

    # Untrusted peer -> ignore XFF.
    assert resolve_client_ip(req, ["10.0.0.0/8"]) == "172.18.0.5"

    # Trusted proxy peer -> walk XFF right-to-left, pick rightmost untrusted IP.
    assert resolve_client_ip(req, ["172.18.0.0/16"]) == "203.0.113.9"
