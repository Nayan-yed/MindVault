"""In-memory sliding-window rate limiter with bounded memory and trusted-proxy IP resolution.

IMPORTANT OPERATIONAL NOTES:
1. This limiter lives in process memory and assumes a SINGLE API process. When
   Redis is added in a later phase, rate limiting should move to Redis.
2. With ``MINDVAULT_TRUSTED_PROXY_CIDRS`` kept empty (the default), ``X-Forwarded-For``
   is ignored so attackers cannot spoof IPs to bypass limits. Behind the Next.js
   ``/api/*`` proxy, all browser traffic therefore shares the proxy container's IP:
   - The IP-only login limit is set much higher than the ``(IP, email)`` limit so
     users don't easily lock each other out.
   - However, the ``(IP, email)`` bucket is effectively global per email behind
     the proxy, meaning someone can temporarily block logins for a known email
     until the window expires.
"""

import ipaddress
import math
import time
from collections import OrderedDict, deque
from collections.abc import Sequence

from fastapi import Request

IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network


class InMemoryRateLimiter:
    """Bounded-memory sliding-window limiter using LRU + expiration eviction."""

    def __init__(self, *, max_keys: int = 10_000) -> None:
        self._max_keys = max_keys
        self._buckets: OrderedDict[str, tuple[float, deque[float]]] = OrderedDict()

    def check_and_record(
        self,
        key: str,
        *,
        limit: int,
        window_seconds: int,
        now: float | None = None,
    ) -> tuple[bool, int]:
        """Return ``(allowed, retry_after_seconds)`` and record the attempt if allowed."""
        current = time.monotonic() if now is None else now
        cutoff = current - window_seconds

        self._evict_expired(current)

        entry = self._buckets.get(key)
        if entry is None:
            timestamps: deque[float] = deque()
        else:
            _, timestamps = entry
            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()

        if len(timestamps) >= limit:
            retry_after = max(1, math.ceil(timestamps[0] + window_seconds - current))
            self._buckets[key] = (current + window_seconds, timestamps)
            self._buckets.move_to_end(key)
            return False, retry_after

        timestamps.append(current)
        self._buckets[key] = (current + window_seconds, timestamps)
        self._buckets.move_to_end(key)

        while len(self._buckets) > self._max_keys:
            self._buckets.popitem(last=False)

        return True, 0

    def _evict_expired(self, current: float) -> None:
        # Remove expired entries from the oldest end first; only do a full sweep
        # if the dictionary is near capacity so normal requests stay O(1).
        while self._buckets:
            oldest_key, (expires_at, _) = next(iter(self._buckets.items()))
            if expires_at <= current:
                self._buckets.pop(oldest_key)
            else:
                break

        if len(self._buckets) >= self._max_keys:
            expired = [k for k, (exp, _) in self._buckets.items() if exp <= current]
            for k in expired:
                self._buckets.pop(k, None)


def _parse_networks(cidrs: Sequence[str]) -> list[IPNetwork]:
    return [ipaddress.ip_network(cidr, strict=False) for cidr in cidrs]


def _ip_in_networks(raw_ip: str, networks: Sequence[IPNetwork]) -> bool:
    try:
        addr = ipaddress.ip_address(raw_ip)
    except ValueError:
        return False
    return any(addr in net for net in networks)


def resolve_client_ip(request: Request, trusted_proxy_cidrs: Sequence[str]) -> str:
    """Resolve client IP without blindly trusting ``X-Forwarded-For``.

    Only when ``request.client.host`` belongs to ``trusted_proxy_cidrs`` do we
    walk ``X-Forwarded-For`` right-to-left and pick the rightmost untrusted IP.
    """
    peer = request.client.host if request.client else "unknown"
    if not trusted_proxy_cidrs:
        return peer

    networks = _parse_networks(trusted_proxy_cidrs)
    if not _ip_in_networks(peer, networks):
        return peer

    xff = request.headers.get("x-forwarded-for")
    if not xff:
        return peer

    parts = [part.strip() for part in xff.split(",") if part.strip()]
    for candidate in reversed(parts):
        if not _ip_in_networks(candidate, networks):
            return candidate
    return peer
