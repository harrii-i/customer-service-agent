"""Storage for long-term customer memories in ChromaDB.

Every function here takes a `user_id` and every query filters on it. That is
the isolation guarantee, and it is enforced in the query rather than by a
caller remembering to check afterwards — the same reasoning as
`get_conversation_for_user` on the SQL side.
"""

import logging
import uuid
from collections.abc import Sequence

from app.chroma import memory_collection, similarity
from app.config import get_settings

logger = logging.getLogger("csam.memory.store")

settings = get_settings()


def save(user_id: str, content: str, memory_type: str) -> str:
    """Store one durable fact. Returns its id."""
    memory_id = str(uuid.uuid4())
    memory_collection().add(
        ids=[memory_id],
        documents=[content],
        metadatas=[{"user_id": user_id, "type": memory_type}],
    )
    # The fact itself is not logged: it is customer data.
    logger.info("memory saved user_id=%s type=%s", user_id, memory_type)
    return memory_id


def save_many(user_id: str, memories: Sequence[dict]) -> list[str]:
    if not memories:
        return []
    ids = [str(uuid.uuid4()) for _ in memories]
    memory_collection().add(
        ids=ids,
        documents=[m["content"] for m in memories],
        metadatas=[{"user_id": user_id, "type": m["type"]} for m in memories],
    )
    logger.info("memories saved user_id=%s count=%d", user_id, len(ids))
    return ids


def search(
    user_id: str,
    query: str,
    top_k: int,
    exclude_types: Sequence[str] = (),
) -> list[dict]:
    """Nearest memories *for this user*, with their similarity attached.

    Filtering happens inside the Chroma query via `where`, so another
    customer's memory is never a candidate in the first place.

    `exclude_types` is applied in that same `where`, not afterwards, and the
    difference is the whole point. `top_k` is a budget of result slots: a
    caller that discards some of what comes back has already spent those slots
    and cannot get them refilled. Excluding here means the budget is spent
    only on memories the caller can actually use — see `memory.retriever`,
    where the profile types are fetched separately and would otherwise crowd
    every relevant memory out of the top `top_k`.
    """
    collection = memory_collection()
    if collection.count() == 0 or not query.strip():
        return []

    # Chroma rejects an empty `$nin` list, so the clause is added only when
    # there is something to exclude rather than passed in a degenerate form.
    where: dict = {"user_id": user_id}
    if exclude_types:
        where = {
            "$and": [
                {"user_id": user_id},
                {"type": {"$nin": list(exclude_types)}},
            ]
        }

    result = collection.query(
        query_texts=[query],
        n_results=min(top_k, collection.count()),
        where=where,
    )
    if not result["ids"] or not result["ids"][0]:
        return []

    return [
        {
            "id": memory_id,
            "content": document,
            "type": metadata.get("type", "fact"),
            "similarity": similarity(distance),
        }
        for memory_id, document, metadata, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        )
    ]


def all_for_user(user_id: str) -> list[dict]:
    """Every memory held for one customer. Used by tests and by the
    deduplicator's cold path, not on the request path."""
    result = memory_collection().get(where={"user_id": user_id})
    return [
        {"id": i, "content": d, "type": m.get("type", "fact")}
        for i, d, m in zip(result["ids"], result["documents"], result["metadatas"])
    ]


def by_types(user_id: str, types: Sequence[str]) -> list[dict]:
    """Every memory this user holds of the given types, no similarity involved.

    Used for the stable "profile" facts — identity, the appliances owned —
    that a customer expects recalled regardless of how they phrase the
    question. A meta-question ("who am I?", "what do you know about me?")
    shares no words with a declarative fact and so scores far below the
    relevance floor; gating those on similarity is what made the agent claim
    it knew nothing while the facts sat in the store. The `type` filter runs
    inside the Chroma query, and `user_id` still bounds it.
    """
    if not types:
        return []
    result = memory_collection().get(
        where={"$and": [{"user_id": user_id}, {"type": {"$in": list(types)}}]}
    )
    return [
        {"id": i, "content": d, "type": m.get("type", "fact")}
        for i, d, m in zip(result["ids"], result["documents"], result["metadatas"])
    ]


def get_owned(user_id: str, memory_id: str) -> dict | None:
    """One memory, only if this user owns it.

    Ownership is part of the lookup, not a check the caller performs after
    fetching. Fetch-then-compare is the shape that leaks when someone later
    forgets the compare.
    """
    result = memory_collection().get(ids=[memory_id], where={"user_id": user_id})
    if not result["ids"]:
        return None
    return {
        "id": result["ids"][0],
        "content": result["documents"][0],
        "type": result["metadatas"][0].get("type", "fact"),
    }


def delete_one(user_id: str, memory_id: str) -> bool:
    """Delete a single memory this user owns. False if it is not theirs."""
    if get_owned(user_id, memory_id) is None:
        return False
    memory_collection().delete(ids=[memory_id])
    logger.info("memory deleted user_id=%s", user_id)
    return True


def delete_for_user(user_id: str) -> int:
    existing = memory_collection().get(where={"user_id": user_id}, include=[])["ids"]
    if existing:
        memory_collection().delete(ids=existing)
    return len(existing)
