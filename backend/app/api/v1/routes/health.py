"""Liveness and readiness probes.

* ``/live``  - "is the process running?" Never touches dependencies, so a slow
  database cannot make an orchestrator restart a healthy process.
* ``/ready`` - "can this instance serve traffic?" Checks the database with a
  bounded timeout and returns 503 when it is unavailable, so load balancers and
  ``depends_on: service_healthy`` stop routing to it.
"""

import asyncio
import logging
from typing import Literal

from fastapi import APIRouter, Request, Response, status
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/health", tags=["health"])


class LiveResponse(BaseModel):
    status: Literal["ok"]


class ReadyResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    checks: dict[str, Literal["ok", "error"]]


async def _check_database(engine: AsyncEngine, timeout_seconds: float) -> bool:
    try:
        async with asyncio.timeout(timeout_seconds):
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:  # any failure (timeout, refused, auth) means "not ready"
        logger.warning("Readiness check failed: database unreachable", extra={"error": repr(exc)})
        return False


@router.get("/live", response_model=LiveResponse)
async def live() -> LiveResponse:
    return LiveResponse(status="ok")


@router.get(
    "/ready",
    response_model=ReadyResponse,
    responses={503: {"model": ReadyResponse, "description": "A dependency is unavailable"}},
)
async def ready(request: Request, response: Response) -> ReadyResponse:
    engine: AsyncEngine = request.app.state.engine
    timeout: float = request.app.state.settings.db_ready_timeout_seconds

    db_ok = await _check_database(engine, timeout)
    if not db_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadyResponse(
        status="ok" if db_ok else "unavailable",
        checks={"database": "ok" if db_ok else "error"},
    )
