"""A NUL byte in customer text must not read as a database outage.

PostgreSQL cannot store 0x00 in a text or jsonb column, and the driver refuses
the parameter rather than truncating. JSON can carry one, so any client can
send one, and three endpoints passed customer text straight to an INSERT.

What came back was `503 Database unavailable`, because psycopg's `DataError`
is a `SQLAlchemyError` and `app.main` maps those to a 503 — plus an ERROR log
recording a database failure. A malformed field was reported as the server
being down, on the one signal that should always mean exactly that.

These tests are written against the three endpoints rather than against
`strip_nul`, because the unit is not where the bug was: the bug was that
untrusted text reached the database at all.
"""

import pytest
from fastapi.testclient import TestClient

from app.text import strip_nul
from tests.conftest import PASSWORD

NUL = "\x00"


def test_a_chat_message_containing_a_nul_is_answered(
    client: TestClient, account
):
    conversation_id = client.post("/conversations", json={}).json()[
        "conversation_id"
    ]

    response = client.post(
        "/chat",
        json={
            "conversation_id": conversation_id,
            "message": f"my{NUL} fridge is humming",
        },
    )

    assert response.status_code == 200, response.text
    # And the transcript holds the message with the byte gone, not a
    # half-written row.
    detail = client.get(f"/conversations/{conversation_id}").json()
    stored = [m["content"] for m in detail["messages"] if m["role"] == "user"]
    assert stored == ["my fridge is humming"]


def test_a_nul_in_a_chat_message_is_never_a_503(client: TestClient, account):
    """The specific misreport, pinned on its own.

    A 400 would be a defensible answer too; a 503 is not, whatever else
    changes here.
    """
    conversation_id = client.post("/conversations", json={}).json()[
        "conversation_id"
    ]

    response = client.post(
        "/chat",
        json={"conversation_id": conversation_id, "message": f"hi{NUL}there"},
    )

    assert response.status_code != 503


def test_a_nul_in_a_signup_name_does_not_fail_the_signup(make_client):
    response = make_client().post(
        "/auth/signup",
        json={
            "name": f"Ada{NUL} Lovelace",
            "email": "nul-name@example.com",
            "password": PASSWORD,
        },
    )

    assert response.status_code == 201, response.text
    assert response.json()["name"] == "Ada Lovelace"


def test_a_nul_in_a_conversation_title_does_not_fail_the_create(
    client: TestClient, account
):
    response = client.post("/conversations", json={"title": f"Lea{NUL}k"})

    assert response.status_code == 201, response.text
    titles = [c["title"] for c in client.get("/conversations").json()]
    assert titles == ["Leak"]


def test_a_name_that_is_only_nul_is_still_rejected(make_client):
    """Stripping must not turn an empty name into a valid one: the byte is
    removed *before* the length check, so what is left is what is validated."""
    response = make_client().post(
        "/auth/signup",
        json={"name": NUL, "email": "empty-name@example.com", "password": PASSWORD},
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "value, expected",
    [
        (f"a{NUL}b", "ab"),
        (NUL, ""),
        ("plain", "plain"),
        # Everything else a message may legitimately carry is left alone.
        ("line\nbreak\ttab", "line\nbreak\ttab"),
        ("emoji 🧊 and ünïcode", "emoji 🧊 and ünïcode"),
    ],
)
def test_strip_nul_removes_only_the_byte_that_cannot_be_stored(value, expected):
    assert strip_nul(value) == expected


def test_strip_nul_passes_non_strings_through():
    """So Pydantic still reports a wrong type as a type error, rather than
    this raising a less useful one first."""
    assert strip_nul(7) == 7
    assert strip_nul(None) is None
