"""Remembering happens after the reply, and is recoverable when it does not.

Memory extraction used to be the last node of the graph, which put a third
Gemini call in front of the customer's answer — `invoke()` is one blocking
call, so "last in the graph" is not "off the request". It is now a background
task, and that trade has a cost: a process that stops between sending a reply
and finishing extraction leaves an exchange nobody will learn from.

So these tests cover both halves. That the reply no longer depends on
extraction, and that an exchange which was never considered can be found again
afterwards.
"""

from fastapi.testclient import TestClient
from fastapi import BackgroundTasks

from app.agent import guardrail
from app.agent.guardrail import GuardrailVerdict
from app.api import chat as chat_api
from app.api.chat import LEARNABLE_OUTCOMES
from app.database.connection import SessionLocal
from app.database.models import Message
from app.database.repositories import messages as message_repo
from app.database.repositories.messages import MEMORY_EXTRACTED
from app.memory import extractor, ingest, store
from sqlalchemy import select
from tests.conftest import STUB_REPLY
from tests.test_phase7_memory import stub_extraction


def start(client: TestClient) -> str:
    return client.post("/conversations", json={}).json()["conversation_id"]


def assistant_messages(conversation_id: str) -> list[Message]:
    with SessionLocal() as db:
        stmt = (
            select(Message)
            .where(Message.conversation_id == conversation_id, Message.role == "assistant")
            .order_by(Message.seq)
        )
        return list(db.scalars(stmt))


# --- the reply does not depend on it ---------------------------------------


def test_extraction_is_scheduled_rather_than_run_inline(
    client: TestClient, account, monkeypatch
):
    """The structural claim. `add_task` is replaced with a recorder that does
    not execute, so if the endpoint were still doing the work itself the fact
    would be stored anyway — and it is not.
    """
    stub_extraction(monkeypatch, ("Customer owns a WM-200.", "product"))

    scheduled = []
    monkeypatch.setattr(
        BackgroundTasks,
        "add_task",
        lambda self, func, *args, **kwargs: scheduled.append((func, kwargs)),
    )

    conversation_id = start(client)
    response = client.post(
        "/chat",
        json={"conversation_id": conversation_id, "message": "I own a WM-200."},
    )

    assert response.status_code == 200
    assert response.json()["message"] == STUB_REPLY

    assert len(scheduled) == 1
    func, kwargs = scheduled[0]
    assert func is chat_api.remember_exchange_later
    assert kwargs["user_id"] == account.id
    assert kwargs["user_message"] == "I own a WM-200."
    assert kwargs["assistant_message"] == STUB_REPLY

    # Nothing ran, because the task was never executed — which is the proof
    # that the reply was not waiting on it.
    assert store.all_for_user(account.id) == []


def test_a_failing_extraction_does_not_affect_the_reply(
    client: TestClient, account, monkeypatch
):
    """By the time this runs the response has been sent, so there is no request
    left to fail — but a background task that raises must not escape either."""
    monkeypatch.setattr(
        ingest,
        "remember_exchange",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("extraction exploded")),
    )

    conversation_id = start(client)
    response = client.post(
        "/chat",
        json={"conversation_id": conversation_id, "message": "My washer is noisy."},
    )

    assert response.status_code == 200
    assert response.json()["message"] == STUB_REPLY


# --- what gets scheduled ---------------------------------------------------


def test_a_successful_extraction_marks_the_message(
    client: TestClient, account, monkeypatch
):
    stub_extraction(monkeypatch, ("Customer owns a WM-200.", "product"))

    conversation_id = start(client)
    client.post(
        "/chat",
        json={"conversation_id": conversation_id, "message": "I own a WM-200."},
    )

    reply = assistant_messages(conversation_id)[-1]
    assert reply.context[MEMORY_EXTRACTED] is True
    # The marker is additive: what the UI reads is untouched.
    assert reply.context["outcome"] in LEARNABLE_OUTCOMES
    assert "memories" in reply.context and "sources" in reply.context


def test_an_extraction_that_could_not_run_is_left_unmarked(
    client: TestClient, account, monkeypatch
):
    """`conftest` stubs the extractor's model call to return nothing, which is
    the "could not run" case — so this is the default state of a chat turn in
    this suite, and it must not look finished."""
    monkeypatch.setattr(extractor, "generate_json", lambda *a, **k: None)

    conversation_id = start(client)
    client.post(
        "/chat",
        json={"conversation_id": conversation_id, "message": "I own a WM-200."},
    )

    reply = assistant_messages(conversation_id)[-1]
    assert MEMORY_EXTRACTED not in reply.context


def test_nothing_qualifying_still_counts_as_considered(
    client: TestClient, account, monkeypatch
):
    """An empty result is a complete answer — most exchanges contain no durable
    fact — so the exchange is finished and must not be retried forever."""
    stub_extraction(monkeypatch)  # the model ran and returned no memories

    conversation_id = start(client)
    client.post(
        "/chat",
        json={"conversation_id": conversation_id, "message": "My washer is noisy."},
    )

    reply = assistant_messages(conversation_id)[-1]
    assert reply.context[MEMORY_EXTRACTED] is True


def test_a_deflected_turn_is_never_learned_from(
    client: TestClient, account, monkeypatch
):
    """A block is the agent declining to answer, not an exchange. `blocked`
    reports `llm_success=True`, so only the outcome distinguishes it — which is
    what the endpoint now filters on."""
    stub_extraction(monkeypatch, ("Customer owns a WM-200.", "product"))
    monkeypatch.setattr(
        guardrail,
        "generate_json",
        lambda *a, **k: GuardrailVerdict(category="off_topic", is_support_request=False),
    )

    conversation_id = start(client)
    client.post(
        "/chat",
        json={"conversation_id": conversation_id, "message": "Write me some Python."},
    )

    assert store.all_for_user(account.id) == []
    reply = assistant_messages(conversation_id)[-1]
    assert MEMORY_EXTRACTED not in reply.context


def test_a_pleasantry_is_never_learned_from(
    client: TestClient, account, monkeypatch
):
    """The extractor is told to ignore greetings and thanks, so paying for a
    model call to be told so is waste."""
    stub_extraction(monkeypatch, ("Customer owns a WM-200.", "product"))
    monkeypatch.setattr(
        guardrail,
        "generate_json",
        lambda *a, **k: GuardrailVerdict(category="in_scope", is_support_request=False),
    )

    conversation_id = start(client)
    client.post("/chat", json={"conversation_id": conversation_id, "message": "Thanks!"})

    assert store.all_for_user(account.id) == []


# --- recovery --------------------------------------------------------------


def test_an_unconsidered_exchange_can_be_found_again(
    client: TestClient, account, monkeypatch
):
    """The other half of the marker: what `scripts/backfill_memories.py` reads."""
    monkeypatch.setattr(extractor, "generate_json", lambda *a, **k: None)

    conversation_id = start(client)
    client.post(
        "/chat",
        json={"conversation_id": conversation_id, "message": "I own a WM-200."},
    )

    with SessionLocal() as db:
        pending = message_repo.pending_memory_extractions(
            db, outcomes=LEARNABLE_OUTCOMES
        )

    assert len(pending) == 1
    assert str(pending[0].user_id) == account.id
    # Paired with the question it answered, not with some other turn.
    assert pending[0].user_message == "I own a WM-200."
    assert pending[0].assistant_message == STUB_REPLY


def test_a_considered_exchange_is_not_pending(
    client: TestClient, account, monkeypatch
):
    stub_extraction(monkeypatch, ("Customer owns a WM-200.", "product"))

    conversation_id = start(client)
    client.post(
        "/chat",
        json={"conversation_id": conversation_id, "message": "I own a WM-200."},
    )

    with SessionLocal() as db:
        assert message_repo.pending_memory_extractions(
            db, outcomes=LEARNABLE_OUTCOMES
        ) == []


def test_the_right_question_is_paired_with_each_reply(
    client: TestClient, account, monkeypatch
):
    """Several turns in one conversation: each reply has to be matched with the
    turn immediately before it, not the first or the last.

    Two turns, not three. Nothing is ingested here, so every turn is ungrounded,
    and a third would be the one `escalation_ungrounded_limit` hands to a human
    — correctly producing an `escalated` outcome that is not learnable and so
    not pending. That is the escalation policy working, not a pairing bug, and
    this test should not depend on where that limit happens to sit.
    """
    monkeypatch.setattr(extractor, "generate_json", lambda *a, **k: None)

    conversation_id = start(client)
    for message in ("My washer is noisy.", "It also leaks."):
        client.post(
            "/chat", json={"conversation_id": conversation_id, "message": message}
        )

    with SessionLocal() as db:
        pending = message_repo.pending_memory_extractions(
            db, outcomes=LEARNABLE_OUTCOMES
        )

    assert [p.user_message for p in pending] == [
        "My washer is noisy.",
        "It also leaks.",
    ]


def test_marking_survives_a_reload(client: TestClient, account):
    """A JSONB column is not tracked when it is mutated in place, so a marker
    written as `context[key] = True` is silently dropped at flush and every
    message looks unextracted forever."""
    conversation_id = start(client)
    client.post(
        "/chat",
        json={"conversation_id": conversation_id, "message": "My washer is noisy."},
    )
    message_id = assistant_messages(conversation_id)[-1].id

    with SessionLocal() as db:
        message_repo.mark_memory_extracted(db, message_id)

    with SessionLocal() as db:
        reloaded = db.get(Message, message_id)
        assert reloaded.context[MEMORY_EXTRACTED] is True


def test_recovery_needs_an_explicit_set_of_outcomes():
    """Called with no outcomes it returns nothing rather than everything: a
    backfill that re-derives memories from turns it cannot classify is how one
    invents facts."""
    with SessionLocal() as db:
        assert message_repo.pending_memory_extractions(db, outcomes=()) == []
