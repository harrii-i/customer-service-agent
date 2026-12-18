"""Escalation that reaches a person.

Before this, escalating meant the AI agent sending "let me pass you to a human
agent" and logging a line. No record was created and nobody was told, so the
customer was promised a person who would never arrive — and the agent went on
answering the next message as though it had never said it.

What these tests pin down:

- an escalation creates a handoff a support agent can find;
- while it is open the AI agent is silent, and nothing about the customer's
  messages is sent to Gemini or learned from;
- a support agent can claim, reply and resolve, and two of them cannot both
  claim one conversation;
- resolving hands the conversation back, with what the person said included
  in the history the AI agent sees;
- staff access is reachable only through a handoff, and only by staff.
"""

import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError

from app.agent import nodes
from app.agent.escalation import HANDOFF_REPLY
from app.config import get_settings
from app.database.connection import SessionLocal
from app.database.repositories import handoffs as handoff_repo
from app.database.repositories import users as user_repo
from app.llm.gemini import LlmReply, build_contents
from app.locks import conversation_locks
from app.memory import extractor, store
from app.rag.ingestion import ingest
from tests.conftest import STUB_REPLY, signup

LIMIT = get_settings().escalation_ungrounded_limit
UNANSWERABLE = "What is the maximum spin speed of the WM-900?"


@pytest.fixture
def ingested():
    return ingest()


def start(client: TestClient) -> str:
    return client.post("/conversations", json={}).json()["conversation_id"]


def say(client: TestClient, conversation_id: str, message: str) -> dict:
    response = client.post(
        "/chat", json={"conversation_id": conversation_id, "message": message}
    )
    assert response.status_code == 200, response.text
    return response.json()


def escalate(client: TestClient) -> str:
    """A conversation that has just been handed to a human."""
    conversation_id = start(client)
    for _ in range(LIMIT):
        body = say(client, conversation_id, UNANSWERABLE)
    assert body["message"] == HANDOFF_REPLY
    assert body["handed_off"] is True
    return conversation_id


def the_handoff(staff) -> dict:
    [handoff] = staff.client.get("/staff/handoffs").json()
    return handoff


# --- escalation creates something a person can find ------------------------


def test_an_escalation_lands_in_the_staff_queue(
    client: TestClient, account, staff, ingested
):
    conversation_id = escalate(client)

    handoff = the_handoff(staff)
    assert handoff["conversation_id"] == conversation_id
    assert handoff["customer"]["email"] == account.email
    assert handoff["status"] == "waiting"
    assert handoff["agent_name"] is None
    assert str(LIMIT) in handoff["reason"]
    # The last message is the AI's handover reply, and this customer is still
    # the one most plainly waiting for a person.
    assert handoff["awaiting_reply"] is True


def test_the_customer_can_see_they_are_waiting_for_a_person(
    client: TestClient, account, staff, ingested
):
    conversation_id = escalate(client)

    detail = client.get(f"/conversations/{conversation_id}").json()
    assert detail["handoff"] == {"status": "waiting", "agent_name": None}


def test_an_ordinary_conversation_has_no_handoff(client: TestClient, account):
    conversation_id = start(client)
    say(client, conversation_id, "hello")
    assert client.get(f"/conversations/{conversation_id}").json()["handoff"] is None


def test_only_escalated_conversations_reach_the_queue(
    client: TestClient, account, staff, ingested
):
    """Staff see what was handed to them, not every customer's history."""
    escalate(client)
    quiet = start(client)
    say(client, quiet, "hello")

    queue = staff.client.get("/staff/handoffs").json()
    assert quiet not in [h["conversation_id"] for h in queue]
    assert len(queue) == 1


# --- while a person has it, the AI agent is silent -------------------------


def test_the_ai_agent_does_not_answer_a_handed_off_conversation(
    client: TestClient, account, staff, ingested, prompt_contexts, monkeypatch
):
    extracted = []
    monkeypatch.setattr(
        extractor, "extract", lambda *a, **k: extracted.append(a) or []
    )
    conversation_id = escalate(client)
    generations, extractions = len(prompt_contexts), len(extracted)

    body = say(client, conversation_id, "Hello? Is anyone there?")

    assert body["message"] is None
    assert body["handed_off"] is True
    # Nothing was generated and nothing was learned from the waiting message.
    assert len(prompt_contexts) == generations
    assert len(extracted) == extractions

    # ...but the message itself is kept, for the person who picks this up.
    detail = client.get(f"/conversations/{conversation_id}").json()
    assert detail["messages"][-1]["role"] == "user"
    assert detail["messages"][-1]["content"] == "Hello? Is anyone there?"


def test_a_waiting_message_reaches_the_support_agent(
    client: TestClient, account, staff, ingested
):
    conversation_id = escalate(client)
    say(client, conversation_id, "It is still not spinning.")

    detail = staff.client.get(f"/staff/handoffs/{the_handoff(staff)['id']}").json()
    assert detail["messages"][-1]["content"] == "It is still not spinning."


# --- claiming, replying, resolving -----------------------------------------


def test_claiming_tells_the_customer_who_has_their_conversation(
    client: TestClient, account, staff, ingested
):
    conversation_id = escalate(client)
    handoff = the_handoff(staff)

    response = staff.client.post(f"/staff/handoffs/{handoff['id']}/claim")
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "claimed"

    detail = client.get(f"/conversations/{conversation_id}").json()
    assert detail["handoff"] == {"status": "claimed", "agent_name": staff.name}


def test_claiming_twice_by_the_same_person_is_harmless(
    client: TestClient, account, staff, ingested
):
    escalate(client)
    handoff_id = the_handoff(staff)["id"]

    assert staff.client.post(f"/staff/handoffs/{handoff_id}/claim").status_code == 200
    assert staff.client.post(f"/staff/handoffs/{handoff_id}/claim").status_code == 200


def promote(make_client, email: str, name: str):
    member = signup(make_client(), email=email, name=name)
    with SessionLocal() as db:
        user_repo.set_staff(db, user_repo.get_by_email(db, email), True)
    return member


def test_two_support_agents_cannot_both_claim_one_conversation(
    client: TestClient, account, staff, make_client, ingested
):
    escalate(client)
    handoff_id = the_handoff(staff)["id"]
    colleague = promote(make_client, "colleague@example.com", "Riya Agent")

    assert staff.client.post(f"/staff/handoffs/{handoff_id}/claim").status_code == 200
    taken = colleague.client.post(f"/staff/handoffs/{handoff_id}/claim")
    assert taken.status_code == 409
    assert "Another agent" in taken.json()["detail"]

    # Nor can the colleague answer over the top of the person who has it.
    reply = colleague.client.post(
        f"/staff/handoffs/{handoff_id}/messages", json={"message": "Hi!"}
    )
    assert reply.status_code == 409


def test_a_support_agents_reply_reaches_the_customer(
    client: TestClient, account, staff, ingested
):
    conversation_id = escalate(client)
    handoff_id = the_handoff(staff)["id"]

    response = staff.client.post(
        f"/staff/handoffs/{handoff_id}/messages",
        json={"message": "Hi, I'm Sam. The WM-900 spins at up to 1600 rpm."},
    )
    assert response.status_code == 200, response.text

    last = client.get(f"/conversations/{conversation_id}").json()["messages"][-1]
    assert last["role"] == "agent"
    assert last["author"] == staff.name
    assert last["content"].startswith("Hi, I'm Sam.")


def test_replying_claims_an_unclaimed_handoff(
    client: TestClient, account, staff, ingested
):
    """Whoever answers is the one handling it."""
    escalate(client)
    handoff_id = the_handoff(staff)["id"]

    body = staff.client.post(
        f"/staff/handoffs/{handoff_id}/messages", json={"message": "On it."}
    ).json()

    assert body["status"] == "claimed"
    assert body["agent_name"] == staff.name
    assert body["agent_id"] == staff.id
    assert body["awaiting_reply"] is False


def test_a_new_customer_message_puts_the_handoff_back_to_awaiting_reply(
    client: TestClient, account, staff, ingested
):
    conversation_id = escalate(client)
    handoff_id = the_handoff(staff)["id"]
    staff.client.post(
        f"/staff/handoffs/{handoff_id}/messages", json={"message": "Checking."}
    )

    say(client, conversation_id, "Thanks, any news?")

    assert the_handoff(staff)["awaiting_reply"] is True


def test_an_empty_staff_reply_is_rejected(
    client: TestClient, account, staff, ingested
):
    escalate(client)
    handoff_id = the_handoff(staff)["id"]
    response = staff.client.post(
        f"/staff/handoffs/{handoff_id}/messages", json={"message": "   "}
    )
    assert response.status_code == 400


def test_resolving_hands_the_conversation_back_to_the_ai_agent(
    client: TestClient, account, staff, ingested
):
    conversation_id = escalate(client)
    handoff_id = the_handoff(staff)["id"]

    response = staff.client.post(f"/staff/handoffs/{handoff_id}/resolve")
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "resolved"

    assert client.get(f"/conversations/{conversation_id}").json()["handoff"] is None
    body = say(client, conversation_id, "One more question.")
    assert body["message"] == STUB_REPLY
    assert body["handed_off"] is False

    # It has left the open queue and is in the resolved one.
    assert staff.client.get("/staff/handoffs").json() == []
    resolved = staff.client.get("/staff/handoffs", params={"state": "resolved"}).json()
    assert [h["id"] for h in resolved] == [handoff_id]


def test_the_ai_agent_resumes_knowing_what_the_person_said(
    client: TestClient, account, staff, ingested, stub_llm
):
    """A human's reply is the support side of the conversation. If the AI
    agent could not see it, it would repeat or contradict it."""
    seen_turns: list = []

    def capture(turns, context=None):
        seen_turns.append(list(turns))
        return LlmReply(STUB_REPLY, ok=True)

    conversation_id = escalate(client)
    handoff_id = the_handoff(staff)["id"]
    staff.client.post(
        f"/staff/handoffs/{handoff_id}/messages",
        json={"message": "The WM-900 tops out at 1600 rpm."},
    )
    staff.client.post(f"/staff/handoffs/{handoff_id}/resolve")

    stub_llm.setattr(nodes, "generate_reply", capture)
    say(client, conversation_id, "And the WM-200?")

    turns = seen_turns[-1]
    assert ("agent", "The WM-900 tops out at 1600 rpm.") in turns
    # And it reaches Gemini as the support side, not dropped as unknown.
    roles = [c.role for c in build_contents(turns)]
    texts = [c.parts[0].text for c in build_contents(turns)]
    assert roles[texts.index("The WM-900 tops out at 1600 rpm.")] == "model"


def test_a_resolved_handoff_cannot_be_answered_or_resolved_again(
    client: TestClient, account, staff, ingested
):
    escalate(client)
    handoff_id = the_handoff(staff)["id"]
    staff.client.post(f"/staff/handoffs/{handoff_id}/resolve")

    assert staff.client.post(f"/staff/handoffs/{handoff_id}/resolve").status_code == 409
    reply = staff.client.post(
        f"/staff/handoffs/{handoff_id}/messages", json={"message": "Late reply"}
    )
    assert reply.status_code == 409
    assert "resolved" in reply.json()["detail"]
    claim = staff.client.post(f"/staff/handoffs/{handoff_id}/claim")
    assert claim.status_code == 409


def test_a_conversation_can_be_escalated_again_after_resolution(
    client: TestClient, account, staff, ingested
):
    conversation_id = escalate(client)
    staff.client.post(f"/staff/handoffs/{the_handoff(staff)['id']}/resolve")

    for _ in range(LIMIT):
        body = say(client, conversation_id, UNANSWERABLE)

    assert body["handed_off"] is True
    assert len(staff.client.get("/staff/handoffs").json()) == 1
    resolved = staff.client.get("/staff/handoffs", params={"state": "resolved"}).json()
    assert len(resolved) == 1


def test_the_database_allows_only_one_open_handoff_per_conversation(
    client: TestClient, account, staff, ingested
):
    conversation_id = escalate(client)
    with SessionLocal() as db, pytest.raises(IntegrityError):
        handoff_repo.open_handoff(db, uuid.UUID(conversation_id), reason="again")


def test_a_staff_reply_waits_for_a_customer_turn_in_progress(
    client: TestClient, account, staff, ingested
):
    """Same lock as `/chat`, so the two cannot interleave."""
    conversation_id = escalate(client)
    handoff_id = the_handoff(staff)["id"]

    with conversation_locks.acquire(uuid.UUID(conversation_id)) as acquired:
        assert acquired
        busy = staff.client.post(
            f"/staff/handoffs/{handoff_id}/messages", json={"message": "Hi"}
        )
        resolve = staff.client.post(f"/staff/handoffs/{handoff_id}/resolve")

    assert busy.status_code == 409
    assert resolve.status_code == 409
    # Nothing was half-done: still open, no agent message written.
    assert the_handoff(staff)["status"] == "waiting"


# --- what a support agent can see ------------------------------------------


def test_the_support_agent_sees_the_customers_memories_and_only_theirs(
    client: TestClient, account, other_account, staff, ingested
):
    """The handover reply promises they "will be able to see your account"."""
    store.save(account.id, "Customer owns a WM-900 washing machine.", "product")
    store.save(other_account.id, "Customer's name is Someone Else.", "identity")
    escalate(client)

    detail = staff.client.get(f"/staff/handoffs/{the_handoff(staff)['id']}").json()

    contents = [m["content"] for m in detail["memories"]]
    assert "Customer owns a WM-900 washing machine." in contents
    assert "Customer's name is Someone Else." not in contents


# --- who can reach any of this ---------------------------------------------


STAFF_ROUTES = [
    ("get", "/staff/handoffs"),
    ("get", f"/staff/handoffs/{uuid.uuid4()}"),
    ("post", f"/staff/handoffs/{uuid.uuid4()}/claim"),
    ("post", f"/staff/handoffs/{uuid.uuid4()}/resolve"),
]


@pytest.mark.parametrize("method, path", STAFF_ROUTES)
def test_a_customer_cannot_use_the_staff_routes(
    client: TestClient, account, method, path
):
    assert getattr(client, method)(path).status_code == 403


def test_a_customer_cannot_reply_as_staff(client: TestClient, account):
    response = client.post(
        f"/staff/handoffs/{uuid.uuid4()}/messages", json={"message": "hi"}
    )
    assert response.status_code == 403


@pytest.mark.parametrize("method, path", STAFF_ROUTES)
def test_the_staff_routes_require_authentication_first(make_client, method, path):
    """401 before 403: "who are you" is answered before "are you allowed"."""
    assert getattr(make_client(), method)(path).status_code == 401


def test_a_customer_cannot_make_themselves_staff(client: TestClient, account):
    """There is no endpoint, and the signup body cannot smuggle the flag in."""
    response = client.post(
        "/auth/signup",
        json={
            "name": "Sneaky",
            "email": "sneaky@example.com",
            "password": "correct-horse-battery",
            "is_staff": True,
        },
    )
    assert response.status_code == 201
    assert response.json()["is_staff"] is False


def test_signing_in_reports_staff_access(make_client, staff):
    """So the UI can offer the inbox straight away, not after a reload."""
    fresh = make_client()
    response = fresh.post(
        "/auth/signin",
        json={"email": staff.email, "password": "correct-horse-battery"},
    )
    assert response.json()["is_staff"] is True
    assert fresh.get("/auth/me").json()["is_staff"] is True


def test_an_unknown_handoff_is_a_404_for_staff(staff):
    assert staff.client.get(f"/staff/handoffs/{uuid.uuid4()}").status_code == 404


def test_make_staff_script_grants_and_revokes(client: TestClient, account, monkeypatch):
    import sys

    from scripts import make_staff

    monkeypatch.setattr(sys, "argv", ["make_staff.py", account.email])
    assert make_staff.main() == 0
    assert client.get("/auth/me").json()["is_staff"] is True

    monkeypatch.setattr(sys, "argv", ["make_staff.py", account.email, "--revoke"])
    assert make_staff.main() == 0
    assert client.get("/auth/me").json()["is_staff"] is False

    monkeypatch.setattr(sys, "argv", ["make_staff.py", "nobody@example.com"])
    assert make_staff.main() == 1
