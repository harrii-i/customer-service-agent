"""Rating an assistant reply.

The only signal this system has about whether an *answer* was good: the
evaluation harness measures retrieval, and Gemini is stubbed in tests, so
answer text is otherwise unmeasured.

The test most worth reading is the race. The rating lives in
`messages.context` beside the `memory_extracted` flag, which background
extraction writes moments after the same reply is sent — exactly when a
customer is most likely to click a thumb. Both used to be read-modify-write,
so whichever committed second erased the other.
"""

import logging
import uuid

import pytest
from fastapi.testclient import TestClient

from app.database.connection import SessionLocal
from app.database.models import Message
from app.database.repositories import messages as message_repo


def reply_in_new_conversation(client: TestClient) -> tuple[str, dict]:
    conversation_id = client.post("/conversations", json={}).json()["conversation_id"]
    client.post(
        "/chat", json={"conversation_id": conversation_id, "message": "Hello there"}
    )
    messages = client.get(f"/conversations/{conversation_id}").json()["messages"]
    return conversation_id, messages[-1]


def rate(client: TestClient, message_id: str, rating, comment=None):
    body = {"rating": rating}
    if comment is not None:
        body["comment"] = comment
    return client.put(f"/messages/{message_id}/feedback", json=body)


def stored_feedback(client: TestClient, conversation_id: str) -> str | None:
    messages = client.get(f"/conversations/{conversation_id}").json()["messages"]
    return messages[-1]["feedback"]


def test_a_reply_starts_unrated(client: TestClient, account):
    _, reply = reply_in_new_conversation(client)
    assert reply["role"] == "assistant"
    assert reply["feedback"] is None


def test_a_rating_survives_a_reload(client: TestClient, account):
    conversation_id, reply = reply_in_new_conversation(client)

    response = rate(client, reply["id"], "up")

    assert response.status_code == 200, response.text
    assert response.json() == {"message_id": reply["id"], "rating": "up", "comment": None}
    assert stored_feedback(client, conversation_id) == "up"


def test_a_rating_can_be_changed_and_cleared(client: TestClient, account):
    conversation_id, reply = reply_in_new_conversation(client)

    rate(client, reply["id"], "up")
    rate(client, reply["id"], "down", comment="Did not answer my question")
    assert stored_feedback(client, conversation_id) == "down"

    rate(client, reply["id"], None)
    assert stored_feedback(client, conversation_id) is None


def test_the_comment_is_stored_with_the_rating(client: TestClient, account):
    _, reply = reply_in_new_conversation(client)
    rate(client, reply["id"], "down", comment="  Wrong model number  ")

    with SessionLocal() as db:
        context = db.get(Message, uuid.UUID(reply["id"])).context
    assert context["feedback"] == {"rating": "down", "comment": "Wrong model number"}


def test_rating_keeps_everything_else_in_the_context(client: TestClient, account):
    """`outcome` drives escalation and `memories`/`sources` drive the badges.
    A rating must add a key, never replace the dict."""
    _, reply = reply_in_new_conversation(client)
    with SessionLocal() as db:
        before = dict(db.get(Message, uuid.UUID(reply["id"])).context)

    rate(client, reply["id"], "up")
    rate(client, reply["id"], None)

    with SessionLocal() as db:
        after = db.get(Message, uuid.UUID(reply["id"])).context
    assert after == before


def test_a_rating_is_not_lost_to_memory_extraction_finishing_late(
    client: TestClient, account
):
    """The race, made deterministic.

    A read-modify-write reads the context, builds a new dict, and writes it
    back. Any write that commits between the read and the write-back is
    erased. Here extraction's session has read the row, the customer rates it
    inside that window, then extraction writes. The old implementation wrote
    its pre-rating copy back and the rating vanished.

    The loaded row is held in a variable on purpose. SQLAlchemy's identity
    map references rows weakly; without the reference it is collected, the
    next `get` re-reads from the database, and the window closes before the
    test can exercise it — which made an earlier version of this test pass
    against the buggy code.
    """
    _, reply = reply_in_new_conversation(client)
    message_id = uuid.UUID(reply["id"])

    with SessionLocal() as extraction_session:
        held = extraction_session.get(Message, message_id)  # read: window opens
        assert "feedback" not in held.context
        rate(client, reply["id"], "down")
        message_repo.mark_memory_extracted(extraction_session, message_id)

    with SessionLocal() as db:
        context = db.get(Message, message_id).context
    assert context["feedback"]["rating"] == "down"
    assert context[message_repo.MEMORY_EXTRACTED] is True


def test_extraction_marking_is_not_lost_to_a_rating_either(
    client: TestClient, account
):
    """The same race in the other order."""
    _, reply = reply_in_new_conversation(client)
    message_id = uuid.UUID(reply["id"])

    with SessionLocal() as rating_session:
        held = rating_session.get(Message, message_id)  # read: window opens
        assert message_repo.MEMORY_EXTRACTED not in held.context
        with SessionLocal() as other:
            message_repo.mark_memory_extracted(other, message_id)
        message_repo.merge_context(
            rating_session, message_id, {"feedback": {"rating": "up", "comment": None}}
        )

    with SessionLocal() as db:
        context = db.get(Message, message_id).context
    assert context[message_repo.MEMORY_EXTRACTED] is True
    assert context["feedback"]["rating"] == "up"


def test_only_assistant_replies_can_be_rated(client: TestClient, account):
    conversation_id, _ = reply_in_new_conversation(client)
    messages = client.get(f"/conversations/{conversation_id}").json()["messages"]
    users_own = next(m for m in messages if m["role"] == "user")

    response = rate(client, users_own["id"], "up")
    assert response.status_code == 400


def test_another_customers_reply_cannot_be_rated(
    client: TestClient, account, other_account
):
    conversation_id, reply = reply_in_new_conversation(client)

    response = rate(other_account.client, reply["id"], "down")

    # The same 404 as a message that does not exist: a different answer
    # would confirm the id belongs to someone.
    assert response.status_code == 404
    assert stored_feedback(client, conversation_id) is None


def test_an_unknown_message_is_a_404(client: TestClient, account):
    assert rate(client, str(uuid.uuid4()), "up").status_code == 404


def test_rating_requires_authentication(make_client):
    assert rate(make_client(), str(uuid.uuid4()), "up").status_code == 401


@pytest.mark.parametrize("bad", ["sideways", "", 1, True])
def test_only_up_down_or_null_is_a_rating(client: TestClient, account, bad):
    _, reply = reply_in_new_conversation(client)
    assert rate(client, reply["id"], bad).status_code == 422


def test_an_overlong_comment_is_rejected(client: TestClient, account):
    _, reply = reply_in_new_conversation(client)
    assert rate(client, reply["id"], "down", comment="x" * 1001).status_code == 422


def test_a_nul_in_a_comment_is_not_a_database_outage(client: TestClient, account):
    _, reply = reply_in_new_conversation(client)
    response = rate(client, reply["id"], "down", comment="bad\x00answer")
    assert response.status_code == 200
    assert response.json()["comment"] == "badanswer"


def test_the_comment_is_never_logged(client: TestClient, account, caplog):
    """Invariant 14: customer text is not logged. The rating is; the words
    are not."""
    _, reply = reply_in_new_conversation(client)
    with caplog.at_level(logging.INFO):
        rate(client, reply["id"], "down", comment="my secret complaint")

    assert "my secret complaint" not in caplog.text
    assert "rating=down" in caplog.text
