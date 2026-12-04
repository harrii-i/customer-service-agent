"""Rate limiting: the counter itself, and the two endpoints that use it.

The limiter is tested with an injected clock rather than `time.sleep`. A
sleeping test is slow *and* proves less: it shows that something expired
eventually, not that the boundary is where it was meant to be.

The endpoint tests turn limiting on explicitly. It is off for the rest of the
suite — the suite makes far more requests per client than a person would — so
switching it on here keeps each test honest about the limit it exercises.
"""

import uuid

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.ratelimit import SlidingWindowLimiter
from tests.conftest import PASSWORD, signup

settings = get_settings()


class FakeClock:
    """A clock the test moves by hand."""

    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


# --- the counter -----------------------------------------------------------


def test_requests_under_the_limit_are_allowed():
    limiter = SlidingWindowLimiter(clock=FakeClock())
    for _ in range(3):
        assert limiter.hit("k", limit=3, window=60) is None


def test_the_request_over_the_limit_is_refused():
    limiter = SlidingWindowLimiter(clock=FakeClock())
    for _ in range(3):
        limiter.hit("k", limit=3, window=60)
    retry_after = limiter.hit("k", limit=3, window=60)
    assert retry_after == pytest.approx(60)


def test_keys_are_counted_separately():
    """Per-IP and per-user limits are only limits if one client's traffic
    cannot exhaust another's allowance."""
    limiter = SlidingWindowLimiter(clock=FakeClock())
    limiter.hit("a", limit=1, window=60)
    assert limiter.hit("a", limit=1, window=60) is not None
    assert limiter.hit("b", limit=1, window=60) is None


def test_the_window_slides_rather_than_resetting():
    """A fixed window lets twice the limit through across a boundary, which is
    exactly the burst a limit on an expensive endpoint exists to stop."""
    clock = FakeClock()
    limiter = SlidingWindowLimiter(clock=clock)
    limiter.hit("k", limit=2, window=60)
    clock.advance(30)
    limiter.hit("k", limit=2, window=60)

    # Full, and the first hit is the one that has to age out.
    assert limiter.hit("k", limit=2, window=60) == pytest.approx(30)

    clock.advance(31)  # the first hit is now outside the window, the second is not
    assert limiter.hit("k", limit=2, window=60) is None
    assert limiter.hit("k", limit=2, window=60) is not None


def test_a_refused_request_is_not_counted():
    """Counting rejections would extend the penalty on every retry, turning a
    rate limit into a lockout."""
    clock = FakeClock()
    limiter = SlidingWindowLimiter(clock=clock)
    limiter.hit("k", limit=1, window=60)
    for _ in range(5):
        limiter.hit("k", limit=1, window=60)

    # Only the one accepted hit is in the window, so it clears after 60s and
    # not 60s after the last rejection.
    clock.advance(61)
    assert limiter.hit("k", limit=1, window=60) is None


def test_a_limit_of_zero_disables_the_check():
    limiter = SlidingWindowLimiter(clock=FakeClock())
    for _ in range(10):
        assert limiter.hit("k", limit=0, window=60) is None


def test_stale_keys_are_pruned():
    """One entry per distinct IP, kept forever, is a memory leak an attacker
    can drive on purpose."""
    clock = FakeClock()
    limiter = SlidingWindowLimiter(clock=clock, max_keys=10)
    for i in range(10):
        limiter.hit(f"key-{i}", limit=5, window=60)
    clock.advance(61)
    limiter.hit("fresh", limit=5, window=60)

    assert limiter._windows.keys() == {"fresh"}


def test_live_keys_survive_pruning():
    clock = FakeClock()
    limiter = SlidingWindowLimiter(clock=clock, max_keys=2)
    limiter.hit("old", limit=5, window=60)
    clock.advance(61)
    limiter.hit("recent", limit=5, window=60)
    limiter.hit("newest", limit=5, window=60)

    assert "old" not in limiter._windows
    assert {"recent", "newest"} <= limiter._windows.keys()


# --- the endpoints ---------------------------------------------------------


@pytest.fixture
def limiting(monkeypatch):
    """Rate limiting on, with small limits so a test needs few requests."""
    monkeypatch.setattr(settings, "rate_limit_enabled", True)
    monkeypatch.setattr(settings, "auth_rate_limit", 2)
    monkeypatch.setattr(settings, "chat_rate_limit", 1)
    return monkeypatch


def test_repeated_signin_attempts_are_throttled(limiting, make_client):
    """Argon2id is memory-hard by design, so an unthrottled signin flood is a
    CPU-exhaustion vector against us as much as a brute force against an
    account."""
    client = make_client()
    body = {"email": "nobody@example.com", "password": "wrong-password"}

    assert client.post("/auth/signin", json=body).status_code == 401
    assert client.post("/auth/signin", json=body).status_code == 401

    limited = client.post("/auth/signin", json=body)
    assert limited.status_code == 429
    # Telling a client to back off without saying for how long gets an
    # immediate retry.
    assert int(limited.headers["Retry-After"]) >= 1


def test_signup_shares_the_auth_limit(limiting, make_client):
    """Signup's `409 Email already registered` is an enumeration oracle that
    cannot be closed without an out-of-band email flow. The limit is what makes
    walking a list of addresses through it impractical."""
    client = make_client()
    client.post("/auth/signin", json={"email": "a@example.com", "password": "x" * 10})
    client.post("/auth/signin", json={"email": "b@example.com", "password": "x" * 10})

    response = client.post(
        "/auth/signup",
        json={"name": "Third", "email": "c@example.com", "password": PASSWORD},
    )
    assert response.status_code == 429


def test_chat_is_limited_per_account(limiting, client: TestClient, account):
    conversation_id = client.post("/conversations", json={}).json()[
        "conversation_id"
    ]
    body = {"conversation_id": conversation_id, "message": "My washer is noisy."}

    assert client.post("/chat", json=body).status_code == 200
    assert client.post("/chat", json=body).status_code == 429


def test_one_accounts_chat_limit_does_not_exhaust_anothers(
    limiting, client: TestClient, account, other_account
):
    """Keyed by user id, so a busy customer cannot lock out everyone else."""
    mine = client.post("/conversations", json={}).json()["conversation_id"]
    theirs = other_account.client.post("/conversations", json={}).json()[
        "conversation_id"
    ]

    assert client.post(
        "/chat", json={"conversation_id": mine, "message": "noisy"}
    ).status_code == 200
    assert client.post(
        "/chat", json={"conversation_id": mine, "message": "noisy"}
    ).status_code == 429

    assert other_account.client.post(
        "/chat", json={"conversation_id": theirs, "message": "noisy"}
    ).status_code == 200


def test_an_unauthenticated_chat_is_rejected_as_unauthenticated(
    limiting, make_client
):
    """The limit depends on the authenticated user, so authentication is
    decided first: a request with no token is told it is unauthenticated, not
    that it is rate-limited, and it consumes nobody's allowance."""
    client = make_client()
    body = {"conversation_id": str(uuid.uuid4()), "message": "hi"}
    for _ in range(3):
        assert client.post("/chat", json=body).status_code == 401


def test_a_legitimate_request_is_not_blocked(limiting, client, make_client):
    """A limit that refuses the first real request is not a limit. Raised above
    the signup this test performs, so what is being checked is that signing in
    works at all rather than where the boundary sits."""
    limiting.setattr(settings, "auth_rate_limit", 5)
    email = "limited-but-valid@example.com"
    signup(client, email=email)

    fresh = make_client()
    assert fresh.post(
        "/auth/signin", json={"email": email, "password": PASSWORD}
    ).status_code == 200
