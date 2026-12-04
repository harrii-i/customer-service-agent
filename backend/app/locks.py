"""Serialising the turns of one conversation.

A conversation is inherently sequential: a turn is a reply to the turn before
it. Nothing enforced that. Two `/chat` requests for the same conversation —
a double-submit, a second browser tab, a client retrying after a timeout —
could both persist their user message, both read the same history, and both
run the workflow against the same checkpoint thread. Three things go wrong:

- The transcript interleaves. `seq` still gives a total order, but the order
  can read user-A, user-B, assistant-A, assistant-B, which breaks the
  user-then-assistant pairing the UI renders.
- Both runs write the same LangGraph `thread_id`, so one clobbers the other's
  checkpoint.
- Both derive `recent_outcomes` from the same pre-write history, so neither
  counts the other's outcome and the escalation run is undercounted.

A second concurrent turn is **rejected**, not queued. Waiting would hold a
threadpool worker for the length of two Gemini calls, and the request is
almost certainly a duplicate rather than something the customer meant to send
twice; `409` says so immediately and cheaply.

**Per-process, like `app.ratelimit`.** Correct for the single-process
deployment the embedded vector store already implies, and the first thing to
revisit if that changes. The multi-replica form is a PostgreSQL advisory lock
held on a dedicated connection for the turn — deliberately not used here,
because `/chat` commits several times and a transaction-scoped lock would be
released by the first of those commits, while a session-scoped one taken from
a pooled connection can outlive the connection it was taken on and leak.
"""

import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

logger = logging.getLogger("csam.locks")


@dataclass
class _Entry:
    lock: threading.Lock = field(default_factory=threading.Lock)
    # How many requests currently reference this entry, holding it or waiting
    # to. The entry is removed when the last one leaves, which is what keeps
    # the registry from growing one dead mutex per conversation ever created.
    users: int = 0


class KeyedLocks:
    """One mutex per key, created on demand and discarded when unused."""

    def __init__(self) -> None:
        self._entries: dict[str, _Entry] = {}
        self._guard = threading.Lock()

    @contextmanager
    def acquire(self, key: str) -> Iterator[bool]:
        """Try to take `key`'s lock without blocking.

        Yields True when it was taken — and releases it on the way out —
        or False when someone else holds it, in which case the caller has the
        lock for no part of the body and must not do the work.
        """
        key = str(key)
        with self._guard:
            entry = self._entries.get(key)
            if entry is None:
                entry = _Entry()
                self._entries[key] = entry
            entry.users += 1

        acquired = entry.lock.acquire(blocking=False)
        try:
            yield acquired
        finally:
            if acquired:
                entry.lock.release()
            with self._guard:
                entry.users -= 1
                # Only the last reference removes it, and only while holding
                # the guard, so a waiter cannot be handed an entry that is
                # being deleted out from under it.
                if entry.users <= 0:
                    self._entries.pop(key, None)

    def held(self, key: str) -> bool:
        """Whether `key` is currently locked. For tests and diagnostics."""
        with self._guard:
            entry = self._entries.get(str(key))
            return entry is not None and entry.lock.locked()

    def reset(self) -> None:
        """Drop every entry. For tests, which must not inherit a lock another
        test left behind."""
        with self._guard:
            self._entries.clear()


# One registry for the process, for the same reason the rate limiter is
# shared: two registries would each hand out the same conversation's lock.
conversation_locks = KeyedLocks()
