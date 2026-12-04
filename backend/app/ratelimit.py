"""Request rate limiting.

Two endpoints need it for different reasons, and the reasons decide the keys:

  `/auth/signup`, `/auth/signin`   keyed by **client IP**. There is no account
      yet, so the IP is the only identity available. Argon2id is memory-hard
      by design, which means an unthrottled signin flood is not just a slow
      brute force — it is a CPU and memory exhaustion vector against us.

  `/chat`                          keyed by **user id**, taken from the token.
      One message costs up to two Gemini calls on the request path and one
      more in the background, so an authenticated loop runs up a real bill.
      `max_message_chars` caps how large one request can be; nothing capped
      how many there could be.

The window is a sliding one rather than a fixed bucket: a fixed window lets
twice the limit through across a boundary, which is exactly the burst a limit
on an expensive endpoint is meant to prevent.

**This is per-process state.** It is the right scope today — the embedded
ChromaDB store already makes this a single-process deployment (see
ARCHITECTURE.md) — and it is deliberately the thing to revisit first when that
stops being true: with N replicas each enforces the limit separately, so the
effective limit is N times what is configured. Moving to a shared counter
(Redis) is the scaling step, and `SlidingWindowLimiter` is the only thing that
would have to change.

Nothing here reads `X-Forwarded-For`. A header the client controls is not an
identity, and trusting it would let an attacker rotate their own key and defeat
the limit entirely. Behind a proxy, run uvicorn with `--proxy-headers` and
`--forwarded-allow-ips=<proxy>` so that `request.client.host` is the real
client; that puts the trust decision in the deployment, where it belongs.
"""

import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from fastapi import Depends, HTTPException, Request, status

from app.auth.dependencies import get_current_user
from app.config import get_settings
from app.database.models import User

logger = logging.getLogger("csam.ratelimit")

settings = get_settings()


@dataclass
class _Window:
    """One key's recent hits, and the span they are counted over.

    The span is stored per key so that pruning can tell a stale key from a
    quiet one without knowing which limit produced it.
    """

    span: float
    hits: deque[float] = field(default_factory=deque)


class SlidingWindowLimiter:
    """Counts hits per key over a moving window.

    The clock is injected so the behaviour can be tested exactly rather than
    by sleeping: a rate limiter tested with `time.sleep` is a slow test that
    still does not prove where the boundary is.

    Thread-safe because it has to be: FastAPI runs `def` endpoints in a
    threadpool, so several requests touch this concurrently.
    """

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        max_keys: int = 10_000,
    ) -> None:
        self._clock = clock
        self._max_keys = max_keys
        self._windows: dict[str, _Window] = {}
        self._lock = threading.Lock()

    def hit(self, key: str, limit: int, window: float) -> float | None:
        """Record a request against `key`.

        Returns None when it is allowed, or the number of seconds until the
        oldest hit falls out of the window when it is not. A denied request is
        deliberately *not* recorded: counting rejections would extend the
        penalty every time a client retried, which turns a rate limit into a
        lockout.
        """
        if limit <= 0:
            return None

        now = self._clock()
        with self._lock:
            entry = self._windows.get(key)
            if entry is None:
                entry = _Window(span=window)
                self._windows[key] = entry
            entry.span = window

            cutoff = now - window
            while entry.hits and entry.hits[0] <= cutoff:
                entry.hits.popleft()

            if len(entry.hits) >= limit:
                return max(0.0, entry.hits[0] + window - now)

            entry.hits.append(now)
            if len(self._windows) > self._max_keys:
                self._prune(now)
            return None

    def _prune(self, now: float) -> None:
        """Drop keys whose window has fully elapsed. Caller holds the lock.

        Without this the dictionary grows one entry per distinct IP forever,
        which is a slow memory leak an attacker can drive on purpose.
        """
        stale = [
            key
            for key, entry in self._windows.items()
            if not entry.hits or now - entry.hits[-1] > entry.span
        ]
        for key in stale:
            del self._windows[key]
        if stale:
            logger.debug("pruned %d stale rate-limit keys", len(stale))

    def reset(self) -> None:
        """Forget every key. For tests, which must not inherit each other's
        counts, and for nothing else."""
        with self._lock:
            self._windows.clear()


# One limiter for the process. Shared deliberately: the point is a single
# count per key, so two limiters would each allow the configured limit.
limiter = SlidingWindowLimiter()


def _enforce(key: str, limit: int, window: int, scope: str) -> None:
    """Raise 429 if `key` is over its limit.

    `Retry-After` is populated because a client that is told to back off
    without being told for how long will simply retry immediately.
    """
    if not settings.rate_limit_enabled:
        return

    retry_after = limiter.hit(key, limit=limit, window=float(window))
    if retry_after is None:
        return

    seconds = max(1, math.ceil(retry_after))
    # The key is not logged: for auth it is an IP address and for chat a user
    # id, and neither belongs in a log line that records a routine refusal.
    logger.warning("rate limit exceeded scope=%s retry_after=%ds", scope, seconds)
    raise HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail="Too many requests. Please slow down and try again shortly.",
        headers={"Retry-After": str(seconds)},
    )


def client_ip(request: Request) -> str:
    """The peer address, or a constant when there is none.

    A missing `client` means an ASGI transport that does not report one (an
    in-process test client, for instance). Falling back to one shared bucket
    is the safe direction: it over-counts rather than handing every such
    request its own unlimited key.
    """
    if request.client is None or not request.client.host:
        return "unknown"
    return request.client.host


def limit_auth(request: Request) -> None:
    """Per-IP limit for the credential endpoints.

    Applied to signup as well as signin, and that is the second half of the
    fix for signup's `409 Email already registered`. The 409 is an
    account-enumeration oracle we cannot remove without an out-of-band email
    flow this project has no mail infrastructure for, so the limit is what
    makes walking a list of addresses through it impractical.
    """
    _enforce(
        key=f"auth:{client_ip(request)}",
        limit=settings.auth_rate_limit,
        window=settings.auth_rate_limit_window_seconds,
        scope="auth",
    )


def limit_chat(current_user: User = Depends(get_current_user)) -> User:
    """Per-account limit for `/chat`, and the authenticated user.

    Depending on `get_current_user` rather than taking the request directly is
    what orders the two checks: an unauthenticated request is rejected as
    unauthenticated, not as rate-limited, and the limit is keyed to an account
    that has been proven rather than to one that was claimed.

    Returning the user lets the endpoint depend on this alone, so the limit
    cannot be left off by someone who only remembers to ask for the user.
    """
    _enforce(
        key=f"chat:{current_user.id}",
        limit=settings.chat_rate_limit,
        window=settings.chat_rate_limit_window_seconds,
        scope="chat",
    )
    return current_user
