"""Remembering one exchange: extract, deduplicate, store.

This was a graph node. It is not one any more, and the reason is latency.

`extract_memories` sat on the edge `generate -> extract_memories -> END`, and
`graph.invoke()` is a single blocking call, so the customer waited for a third
Gemini round-trip — plus a similarity search per candidate and a write — after
their answer was already known and before any of it was sent. The code and the
architecture notes both claimed the customer "never waits on it"; they were
wrong, because being *last* in a synchronous graph is not the same as being off
the request.

So the orchestration lives here, as a plain function the API layer schedules as
a background task once the reply has been sent. Nothing about *what* is
remembered changed — same extractor, same deduplicator, same store, same order.

It is still a side effect of a conversation rather than part of answering one,
which is why taking it out of the graph costs nothing: no later node read its
result, and the one guard it carried (never learn from a failed generation) is
a property of the finished turn that the caller can see for itself.
"""

import logging
from typing import NamedTuple

from app.memory import deduplicator, extractor, store

logger = logging.getLogger("csam.memory.ingest")


class Remembered(NamedTuple):
    """What happened to one exchange.

    `attempted` distinguishes "the model ran and nothing qualified" from "the
    model could not be reached", which look identical in the count. The
    difference is the whole basis of recovery: an exchange that was considered
    is finished, and one that could not be considered should be retried.
    """

    attempted: bool
    stored: int


def remember_exchange(
    user_id: str, user_message: str, assistant_message: str
) -> Remembered:
    """Extract durable facts from one exchange and store the new ones.

    Never raises. This runs after the response has gone out, so there is no
    request left to fail: an exception here would only reach the server's
    background-task handler and be logged out of context. Failing to remember
    must never look like failing to reply, and by this point it cannot.
    """
    try:
        candidates = extractor.extract(user_message, assistant_message)
    except Exception:
        logger.exception("memory extraction raised; nothing remembered")
        return Remembered(attempted=False, stored=0)

    if candidates is None:
        # The model could not be reached or returned nothing parsable. Not the
        # same as an empty result, and recorded as unattempted so it can be
        # picked up again later.
        return Remembered(attempted=False, stored=0)

    try:
        fresh = deduplicator.filter_new(user_id, candidates)
        if fresh:
            store.save_many(user_id, fresh)
    except Exception:
        # Extraction succeeded but the vector store did not. The exchange was
        # considered, but the facts it yielded were lost, so this is reported
        # as unattempted too — a retry is the right outcome.
        logger.exception("storing memories failed; nothing remembered")
        return Remembered(attempted=False, stored=0)

    logger.info(
        "memory extraction: %d candidate(s), %d stored", len(candidates), len(fresh)
    )
    return Remembered(attempted=True, stored=len(fresh))
