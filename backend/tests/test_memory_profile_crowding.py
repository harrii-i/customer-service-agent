"""The profile facts must not crowd out the memories retrieved for a message.

`memory_always_types` surfaces identity and product facts on every turn, by
design. They are fetched separately, by type. The similarity search is for
*everything else*, and the bug these tests pin down is that it used to fetch
the always-types too and then discard them — spending the `memory_top_k`
budget on results that could never be returned.

A customer with several appliances filled all of it. A memory scoring well
above the relevance floor was then never surfaced at all, and because
`agent.escalation` deliberately does not count profile facts as grounding, the
turn was judged ungrounded: a well-remembered customer could be handed to a
human over a question the agent was holding the answer to.
"""

from app.agent import escalation
from app.config import get_settings
from app.memory import retriever, store

settings = get_settings()

ALWAYS = tuple(settings.memory_always_types)

# Enough same-appliance product facts to fill `memory_top_k` on their own, all
# of them scoring higher against the question than the issue does — the shape
# of a long-standing customer's store, not a contrived one.
CROWDING_PRODUCTS = [
    "Customer owns a WM-200 washing machine.",
    "Customer owns a WM-200 washing machine, registered for warranty.",
    "Customer owns a WM-200 washing machine bought in 2024.",
    "Customer owns a WM-200 washing machine pedestal.",
    "Customer owns a WM-200 washing machine cover plan.",
]
ISSUE = "Customer reported their WM-200 washing machine bangs loudly on the spin cycle."
QUESTION = "my WM-200 washing machine"


def _crowded_store(user_id: str = "crowded") -> str:
    store.save_many(
        user_id,
        [{"content": content, "type": "product"} for content in CROWDING_PRODUCTS]
        + [{"content": ISSUE, "type": "issue"}],
    )
    return user_id


def test_the_issue_outranks_the_profile_facts_it_competes_with():
    """Guards the premise, so a failure below is never ambiguous.

    If the products stopped crowding the top `memory_top_k`, the tests that
    follow would pass whether or not the exclusion worked. This asserts the
    situation they are about actually exists: unfiltered, the issue is pushed
    past the budget, and it clears the relevance floor even so.
    """
    user_id = _crowded_store()
    unfiltered = store.search(user_id, QUESTION, top_k=settings.memory_top_k)

    assert len(unfiltered) == settings.memory_top_k
    assert all(hit["type"] in ALWAYS for hit in unfiltered), (
        "premise broken: the profile facts no longer fill the whole budget"
    )

    full = store.search(user_id, QUESTION, top_k=50)
    issue = next(hit for hit in full if hit["type"] == "issue")
    assert issue["similarity"] >= settings.memory_similarity_threshold


def test_a_relevant_memory_survives_a_crowded_profile():
    user_id = _crowded_store()

    recalled = retriever.retrieve(user_id, QUESTION)

    assert ISSUE in [memory["content"] for memory in recalled]


def test_a_crowded_profile_does_not_make_the_turn_look_ungrounded():
    """The consequence that reaches the customer.

    Retrieval failing quietly is bad; retrieval failing quietly *and* being
    read as "the agent found nothing again" is what escalates someone who
    never asked for a human.
    """
    user_id = _crowded_store()

    state = {
        "documents": [],
        "memories": retriever.retrieve(user_id, QUESTION),
    }

    assert escalation.has_grounding(state)


def test_search_still_sees_every_type_by_default():
    """The exclusion belongs to retrieval, not to the store.

    `memory.deduplicator` asks the same function whether a fact is already
    held, and a product fact must still be found — otherwise every repeat
    mention of an appliance is stored again.
    """
    user_id = _crowded_store("dedup-view")

    hits = store.search(user_id, "WM-200 washing machine", top_k=50)

    assert {hit["type"] for hit in hits} == {"product", "issue"}


def test_exclusion_does_not_weaken_the_isolation_guarantee():
    """The `where` clause that bounds a search to one customer is the same one
    the type exclusion is added to, so the two have to be checked together.

    `test_phase7_memory` proves isolation on the unfiltered path. This proves
    it on the filtered one, because a `$and` assembled wrongly is exactly the
    kind of mistake that silently drops a condition.
    """
    store.save_many(
        "owner",
        [
            {"content": "Customer owns a WM-200 washing machine.", "type": "product"},
            {"content": ISSUE, "type": "issue"},
        ],
    )

    assert store.search("intruder", QUESTION, top_k=10, exclude_types=ALWAYS) == []
    assert retriever.retrieve("intruder", QUESTION) == []
    # ...and the owner is unaffected.
    assert ISSUE in [m["content"] for m in retriever.retrieve("owner", QUESTION)]


def test_excluding_nothing_is_not_an_empty_filter():
    """Chroma rejects an empty `$nin`, so the clause has to be left out
    entirely rather than passed in a degenerate form."""
    user_id = _crowded_store("no-exclusions")

    assert store.search(user_id, QUESTION, top_k=5, exclude_types=())


def test_the_profile_cap_keeps_identity_over_a_long_appliance_list():
    """`memory_profile_limit` caps the profile so it cannot swamp the prompt.

    Which facts it kept used to be whatever order Chroma returned, so a
    customer with enough appliances could lose their own name — the exact
    question ("who am I?") these types are surfaced unconditionally to answer.
    """
    user_id = "many-appliances"
    store.save_many(
        user_id,
        [
            {"content": f"Customer owns appliance number {i}.", "type": "product"}
            for i in range(settings.memory_profile_limit + 4)
        ]
        # Stored last, so insertion order alone would drop it.
        + [{"content": "Customer's name is Dev.", "type": "identity"}],
    )

    recalled = retriever.retrieve(user_id, "hello")

    assert len(recalled) == settings.memory_profile_limit
    assert "Customer's name is Dev." in [memory["content"] for memory in recalled]
