"""One turn of a conversation at a time.

Two `/chat` requests for the same conversation used to be able to run together
and interleave: both persist their question, both read the same history, both
write the same checkpoint thread, and neither counts the other's outcome.

Concurrency is awkward to test honestly. These tests do not start threads and
hope — the lock is a real mutex in this process, so a test that holds it is
indistinguishable, from the endpoint's point of view, from another request
holding it. That makes the assertion deterministic rather than timing-dependent.
"""

import threading

from fastapi.testclient import TestClient

from app.locks import KeyedLocks, conversation_locks


# --- the registry ----------------------------------------------------------


def test_a_key_can_be_taken_once():
    locks = KeyedLocks()
    with locks.acquire("a") as first:
        assert first is True
        with locks.acquire("a") as second:
            assert second is False


def test_different_keys_do_not_block_each_other():
    locks = KeyedLocks()
    with locks.acquire("a") as first, locks.acquire("b") as second:
        assert first is True
        assert second is True


def test_a_key_is_free_again_afterwards():
    locks = KeyedLocks()
    with locks.acquire("a"):
        pass
    with locks.acquire("a") as again:
        assert again is True


def test_entries_do_not_accumulate():
    """A mutex per conversation, kept forever, grows once per conversation
    ever created."""
    locks = KeyedLocks()
    for i in range(50):
        with locks.acquire(f"c-{i}"):
            pass
    assert locks._entries == {}


def test_an_entry_survives_while_someone_is_waiting_on_it():
    """The reference count is what stops the holder's cleanup from deleting an
    entry a second caller is about to use."""
    locks = KeyedLocks()
    with locks.acquire("a"):
        with locks.acquire("a") as second:
            assert second is False
        # The failed attempt released its reference but not the lock itself.
        assert locks.held("a") is True
    assert locks.held("a") is False


def test_the_lock_is_released_even_if_the_body_raises():
    locks = KeyedLocks()
    try:
        with locks.acquire("a"):
            raise RuntimeError("turn failed")
    except RuntimeError:
        pass
    assert locks.held("a") is False
    assert locks._entries == {}


def test_a_lock_is_held_across_threads():
    """Sync endpoints run in a threadpool, so the mutex has to mean something
    between threads and not merely within one."""
    locks = KeyedLocks()
    outcome: list[bool] = []
    with locks.acquire("a"):

        def attempt() -> None:
            with locks.acquire("a") as acquired:
                outcome.append(acquired)

        thread = threading.Thread(target=attempt)
        thread.start()
        thread.join()

    assert outcome == [False]


# --- the endpoint ----------------------------------------------------------


def test_a_concurrent_turn_is_refused(client: TestClient, account):
    """A duplicate is rejected rather than queued: waiting would hold a
    threadpool worker for the length of two Gemini calls, and the request is
    almost certainly a double-submit."""
    conversation_id = client.post("/conversations", json={}).json()[
        "conversation_id"
    ]

    with conversation_locks.acquire(conversation_id) as acquired:
        assert acquired, "the test must hold the lock for this to prove anything"
        response = client.post(
            "/chat",
            json={"conversation_id": conversation_id, "message": "My washer leaks."},
        )

    assert response.status_code == 409
    assert "already being generated" in response.json()["detail"]


def test_a_refused_turn_leaves_no_trace(client: TestClient, account):
    """The rejection happens before anything is written, so a duplicate cannot
    put a question into the transcript that never got an answer."""
    conversation_id = client.post("/conversations", json={}).json()[
        "conversation_id"
    ]

    with conversation_locks.acquire(conversation_id):
        client.post(
            "/chat",
            json={"conversation_id": conversation_id, "message": "My washer leaks."},
        )

    detail = client.get(f"/conversations/{conversation_id}").json()
    assert detail["messages"] == []


def test_another_conversation_is_unaffected(client: TestClient, account):
    """The lock is per conversation, not a global one: a slow turn in one must
    not stall every other conversation the customer has."""
    busy = client.post("/conversations", json={}).json()["conversation_id"]
    free = client.post("/conversations", json={}).json()["conversation_id"]

    with conversation_locks.acquire(busy):
        response = client.post(
            "/chat", json={"conversation_id": free, "message": "My washer leaks."}
        )

    assert response.status_code == 200


def test_sequential_turns_are_unaffected(client: TestClient, account):
    """The ordinary case: the lock is released at the end of a turn, so the
    next message in the same conversation goes through."""
    conversation_id = client.post("/conversations", json={}).json()[
        "conversation_id"
    ]
    for _ in range(3):
        response = client.post(
            "/chat",
            json={"conversation_id": conversation_id, "message": "Still noisy."},
        )
        assert response.status_code == 200
    assert conversation_locks.held(conversation_id) is False
