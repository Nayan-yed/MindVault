import json
import logging
import uuid

import httpx
import pytest

from app.core.logging import JsonFormatter, RequestIdFilter
from app.core.request_context import request_id_var

LIVE = "/api/v1/health/live"


async def test_generates_request_id_when_missing(client: httpx.AsyncClient) -> None:
    response = await client.get(LIVE)

    request_id = response.headers["X-Request-ID"]
    assert uuid.UUID(request_id).version == 4


async def test_echoes_valid_incoming_request_id(client: httpx.AsyncClient) -> None:
    response = await client.get(LIVE, headers={"X-Request-ID": "abc-123-DEF"})

    assert response.headers["X-Request-ID"] == "abc-123-DEF"


@pytest.mark.parametrize(
    "bad_id",
    [
        "a" * 65,  # too long
        "has spaces",
        "inject\\nnewline",
        "semi;colon",
    ],
)
async def test_replaces_invalid_incoming_request_id(client: httpx.AsyncClient, bad_id: str) -> None:
    response = await client.get(LIVE, headers={"X-Request-ID": bad_id})

    returned = response.headers["X-Request-ID"]
    assert returned != bad_id
    assert uuid.UUID(returned).version == 4


async def test_each_request_gets_a_distinct_id(client: httpx.AsyncClient) -> None:
    first = await client.get(LIVE)
    second = await client.get(LIVE)

    assert first.headers["X-Request-ID"] != second.headers["X-Request-ID"]


def test_json_log_line_contains_request_id_and_extra_fields() -> None:
    record = logging.makeLogRecord(
        {"name": "test", "levelname": "INFO", "msg": "hello %s", "args": ("world",)}
    )
    record.__dict__["path"] = "/x"
    token = request_id_var.set("req-42")
    try:
        RequestIdFilter().filter(record)
        line = json.loads(JsonFormatter().format(record))
    finally:
        request_id_var.reset(token)

    assert line["message"] == "hello world"
    assert line["request_id"] == "req-42"
    assert line["path"] == "/x"
    assert line["level"] == "INFO"
