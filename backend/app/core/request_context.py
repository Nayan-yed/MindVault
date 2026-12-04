"""Per-request context stored in contextvars.

A ``ContextVar`` is isolated per asyncio task, so concurrent requests never see each
other's request ID, and any code (services, adapters, log formatters) can read it
without it being passed through every function signature.
"""

from contextvars import ContextVar

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)


def get_request_id() -> str | None:
    return request_id_var.get()
