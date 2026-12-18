"""Test fixtures.

Tests run against a real PostgreSQL database (never SQLite) so that the
UUID columns, server-side defaults and cascade behaviour exercised here are
the same ones production uses. Point TEST_DATABASE_URL at a throwaway DB.
"""

import os
import tempfile
from types import SimpleNamespace

import pytest

# Must be set before app modules are imported: the engine is built at import
# time from the settings.
os.environ["DATABASE_URL"] = os.environ.get(
    "TEST_DATABASE_URL",
    "postgresql+psycopg://postgres:postgres@localhost:5432/csam_test",
)
# A throwaway vector store per run. Tests must never read, write or wipe the
# developer's real ./data/chroma.
os.environ["CHROMA_PATH"] = tempfile.mkdtemp(prefix="csam-chroma-test-")
# Tests sign real tokens. A fixed test key keeps runs reproducible and is
# never the key any deployment uses.
os.environ.setdefault("JWT_SECRET", "test-only-secret-at-least-32-bytes-long!!")
# The suite makes far more requests per "client" than any person would, so the
# production limits would fail tests that are not about rate limiting at all.
# Off by default; the rate-limit tests turn it back on for themselves, which
# also keeps each of them explicit about the limit it is exercising.
os.environ["RATE_LIMIT_ENABLED"] = "false"

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import text  # noqa: E402

from app.agent import guardrail as agent_guardrail  # noqa: E402
from app.agent import nodes as agent_nodes  # noqa: E402
from app.chroma import knowledge_collection, memory_collection  # noqa: E402
from app.locks import conversation_locks  # noqa: E402
from app.memory import extractor as memory_extractor  # noqa: E402
from app.ratelimit import limiter as rate_limiter  # noqa: E402
from app.agent.checkpointer import setup_checkpointer  # noqa: E402
from app.database.connection import engine  # noqa: E402
from app.database.models import Base  # noqa: E402
from app.llm.gemini import LlmReply  # noqa: E402
from app.main import app  # noqa: E402

STUB_REPLY = "Stubbed assistant reply."


def pytest_configure(config):
    """Register the marker so `-m evals` / `-m "not evals"` work and pytest
    does not warn about an unknown mark. The retrieval evaluation is a
    measurement run, not a unit test, and is worth being able to select or
    skip on its own."""
    config.addinivalue_line(
        "markers",
        "evals: retrieval evaluation against backend/evals/dataset.json",
    )

# LangGraph owns these and creates them via its own setup(); they are not in
# models.py, so Base.metadata neither creates nor cleans them.
CHECKPOINT_TABLES = ("checkpoints", "checkpoint_blobs", "checkpoint_writes")


@pytest.fixture(scope="session", autouse=True)
def _schema():
    Base.metadata.create_all(bind=engine)
    # Once per session, before any test opens a transaction — LangGraph's
    # migration uses CREATE INDEX CONCURRENTLY and would block on one.
    setup_checkpointer()
    yield
    Base.metadata.drop_all(bind=engine)
    with engine.begin() as connection:
        for table in CHECKPOINT_TABLES + ("checkpoint_migrations",):
            connection.execute(text(f"DROP TABLE IF EXISTS {table} CASCADE"))


@pytest.fixture(autouse=True)
def _clean_tables():
    with engine.begin() as connection:
        connection.execute(
            text("TRUNCATE handoffs, messages, conversations, users RESTART IDENTITY CASCADE")
        )
        # Checkpoints must not leak between tests either: a stale thread would
        # let a test pass on a previous test's workflow state.
        for table in CHECKPOINT_TABLES:
            exists = connection.execute(
                text("SELECT to_regclass(:name)"), {"name": f"public.{table}"}
            ).scalar()
            if exists:
                connection.execute(text(f"TRUNCATE {table} CASCADE"))
    yield


@pytest.fixture(autouse=True)
def _clean_process_state():
    """Reset the two per-process registries between tests.

    Both are module-level singletons by design — a second rate limiter would
    let through the limit again, and a second lock registry would hand out the
    same conversation's mutex twice. That makes them shared mutable state
    across tests, so a test that hits a limit or holds a lock would otherwise
    change the result of the next one.
    """
    rate_limiter.reset()
    conversation_locks.reset()
    yield


@pytest.fixture(autouse=True)
def _clean_vectors():
    """Chroma is process-global; without this, memories and documents leak
    between tests and a test can pass on another test's data."""
    for collection in (memory_collection(), knowledge_collection()):
        ids = collection.get(include=[])["ids"]
        if ids:
            collection.delete(ids=ids)
    yield


@pytest.fixture(autouse=True)
def stub_llm(monkeypatch):
    """No test ever calls Gemini. The suite must be deterministic, offline and
    free, and it must stay that way even on a machine whose .env holds a real
    API key. Tests that care about the LLM re-patch this in their own body."""
    monkeypatch.setattr(
        agent_nodes,
        "generate_reply",
        lambda turns, context=None: LlmReply(STUB_REPLY, ok=True),
    )
    # Extraction is a second Gemini call. Off by default — a test that wants
    # memories written says so explicitly.
    monkeypatch.setattr(
        memory_extractor, "generate_json", lambda *a, **k: None
    )
    # The guardrail's classifier is a third Gemini call. Returning None makes
    # it fail open to in_scope, so by default every message reaches the agent
    # exactly as before; a guardrail test patches this to a real category.
    monkeypatch.setattr(
        agent_guardrail, "generate_json", lambda *a, **k: None
    )
    return monkeypatch


@pytest.fixture
def prompt_contexts(stub_llm) -> list[str | None]:
    """The context block handed to the model on each generation, in order.

    The response alone cannot prove what the agent was *given*. `sources` and
    `memories` say what retrieval found, but an evaluation that reads only
    those would still pass if the retrieved material never reached the prompt
    — which is the failure that matters, because it is the prompt the answer
    is actually grounded in. Recording the `context` argument closes that gap,
    and more than one module needs it, so it lives here.

    One entry per call, so a test spanning two conversations can tell them
    apart. `None` is a real value: it is what `build_context_block` returns
    when nothing was retrieved.
    """
    recorded: list[str | None] = []

    def capture(turns, context=None):
        recorded.append(context)
        return LlmReply(STUB_REPLY, ok=True)

    stub_llm.setattr(agent_nodes, "generate_reply", capture)
    return recorded


@pytest.fixture
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


# --- authentication --------------------------------------------------------

PASSWORD = "correct-horse-battery"


@pytest.fixture
def make_client():
    """Fresh clients with their own cookie jars, for cross-user tests.

    Two accounts in one client would share a cookie jar and the second signup
    would silently replace the first — which is exactly the confusion an
    isolation test must not have.
    """
    opened = []

    def _make() -> TestClient:
        test_client = TestClient(app)
        test_client.__enter__()
        opened.append(test_client)
        return test_client

    yield _make
    for test_client in opened:
        test_client.__exit__(None, None, None)


def signup(test_client: TestClient, email: str, name: str = "Test Person"):
    """Create an account on this client. The httpOnly cookie is stored in the
    client's jar, so every later request on it is authenticated."""
    response = test_client.post(
        "/auth/signup", json={"name": name, "email": email, "password": PASSWORD}
    )
    assert response.status_code == 201, response.text
    body = response.json()
    return SimpleNamespace(
        id=body["id"],
        name=body["name"],
        email=body["email"],
        token=body["access_token"],
        headers={"Authorization": f"Bearer {body['access_token']}"},
        client=test_client,
    )


@pytest.fixture
def account(client: TestClient):
    """The signed-in account under test. `client` is authenticated afterwards."""
    return signup(client, email="primary@example.com")


@pytest.fixture
def other_account(make_client):
    """A second, unrelated customer — the one who must never see the first's
    conversations or memories."""
    return signup(make_client(), email="other@example.com", name="Someone Else")


@pytest.fixture
def user_id(account) -> str:
    """The authenticated user's id, as ChromaDB and the graph see it."""
    return account.id


@pytest.fixture
def staff(make_client):
    """A support agent, signed in on their own client.

    Promoted the only way the application allows — through the repository
    `scripts/make_staff.py` uses, never through an endpoint, because there is
    no endpoint.
    """
    from app.database.connection import SessionLocal
    from app.database.repositories import users as user_repo

    member = signup(make_client(), email="agent@example.com", name="Sam Agent")
    with SessionLocal() as db:
        user_repo.set_staff(db, user_repo.get_by_email(db, member.email), True)
    return member
