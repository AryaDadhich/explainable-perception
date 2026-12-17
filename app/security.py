"""API-key auth and per-key rate limiting.

Keys come from the API_KEYS env var / Space secret as "name:key,name:key".
Only the key's *name* is ever stored in the audit log, never the key.
Rate limiting is an in-memory token bucket per key: fine for one container;
with several replicas it would move to Redis.
"""
from __future__ import annotations

import hmac
import os
import threading
import time

from fastapi import Header, HTTPException


def _load_keys() -> dict[str, str]:
    raw = os.getenv("API_KEYS", "")
    keys = {}
    for part in filter(None, (p.strip() for p in raw.split(","))):
        name, _, key = part.partition(":")
        if name and key:
            keys[key] = name
    if os.getenv("DEMO_KEY"):                       # public, tightly limited
        keys[os.environ["DEMO_KEY"]] = "demo"
    return keys


KEYS = _load_keys()
LIMITS = {  # requests per minute (capacity, refill per second)
    "demo": (int(os.getenv("DEMO_RPM", "20")),),
}
DEFAULT_RPM = int(os.getenv("DEFAULT_RPM", "120"))


class TokenBucket:
    def __init__(self):
        self._b: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def take(self, name: str, cost: float = 1.0) -> bool:
        rpm = LIMITS.get(name, (DEFAULT_RPM,))[0]
        cap, rate = float(rpm), rpm / 60.0
        now = time.monotonic()
        with self._lock:
            tokens, last = self._b.get(name, (cap, now))
            tokens = min(cap, tokens + (now - last) * rate)
            if tokens < cost:
                self._b[name] = (tokens, now)
                return False
            self._b[name] = (tokens - cost, now)
            return True


BUCKET = TokenBucket()


def require_key(x_api_key: str = Header(default="")) -> str:
    """FastAPI dependency: returns the key's name or raises 401/429."""
    name = None
    for key, n in KEYS.items():
        if x_api_key and hmac.compare_digest(x_api_key, key):
            name = n
            break
    if name is None:
        raise HTTPException(401, "missing or invalid X-API-Key")
    if not BUCKET.take(name):
        raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": "10"})
    return name
