"""Retrieving a customer's long-term memories for the current message.

Returns plain dicts shaped like the API's `MemoryOut`, so what the agent was
given and what the customer is shown are the same objects. The UI can never
display a memory the agent did not actually receive.
"""

import logging

from app.config import get_settings
from app.memory import store

logger = logging.getLogger("csam.memory.retriever")

settings = get_settings()


def retrieve(user_id: str, query: str, top_k: int | None = None) -> list[dict]:
    """This user's relevant memories for the current message.

    Two sources, merged:

    - The stable profile facts (identity, products owned) are surfaced
      unconditionally. A customer asking "who am I?" or "what do you know about
      me?" shares no words with "Customer's name is …", so those facts score
      far below any usable relevance floor; gating them on similarity made the
      agent deny knowing what it held. See `memory_always_types`.
    - Everything else (issues, preferences) stays similarity-gated. Without a
      floor every message recalls the nearest memory whether or not it relates,
      and the agent would open a delivery question by mentioning an old noise.
    """
    always = tuple(settings.memory_always_types)

    profile = _profile(user_id, always)

    # The always-types are excluded *in the query*, not filtered out of its
    # results. They are already being fetched unconditionally above, so a
    # profile fact appearing here is a slot spent on something that will be
    # discarded — and a customer with several appliances can fill every one
    # of them. A memory scoring well above the relevance floor was then never
    # surfaced, and the turn was judged ungrounded (`agent.escalation`
    # discounts profile facts), so a well-remembered customer could be handed
    # to a human over a question the agent held the answer to.
    hits = store.search(
        user_id,
        query,
        top_k=top_k or settings.memory_top_k,
        exclude_types=always,
    )
    gated = [
        {"id": h["id"], "content": h["content"], "type": h["type"]}
        for h in hits
        if h["similarity"] >= settings.memory_similarity_threshold
    ]

    # Profile first; a gated hit that is also a profile fact is already present.
    seen = {m["id"] for m in profile}
    return profile + [m for m in gated if m["id"] not in seen]


def _profile(user_id: str, always: tuple[str, ...]) -> list[dict]:
    """The stable profile facts, capped at `memory_profile_limit`.

    The cap is there so a customer with a long appliance history does not
    swamp the prompt. Which facts it keeps used to be whatever order Chroma
    returned them in, which meant a customer with seven appliances could lose
    their own name to make room for the seventh — the exact question
    (`"who am I?"`) these types are surfaced unconditionally to answer.

    So the types are ranked in the order `memory_always_types` lists them,
    identity before product, and the cap falls on the long tail instead.
    Order within a type is left as Chroma returned it; `sorted` is stable, so
    nothing is reshuffled beyond this.
    """
    facts = store.by_types(user_id, always)
    if len(facts) <= settings.memory_profile_limit:
        return facts
    priority = {name: rank for rank, name in enumerate(always)}
    ranked = sorted(facts, key=lambda m: priority.get(m["type"], len(always)))
    return ranked[: settings.memory_profile_limit]
