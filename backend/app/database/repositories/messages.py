import uuid
from typing import NamedTuple

from sqlalchemy import bindparam, func, literal, select, update
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session, aliased

from app.database.models import Conversation, Message

# Marks an assistant message whose exchange has been considered for memory
# extraction. Absent means "not yet", which is what makes recovery possible:
# extraction now runs after the response is sent, so a process that dies in
# between leaves a reply with no memories and nothing else to say so.
MEMORY_EXTRACTED = "memory_extracted"
# The customer's rating of an assistant reply: {"rating": "up"|"down",
# "comment": str | None}. Absent means not rated.
FEEDBACK = "feedback"


def add_message(
    db: Session,
    conversation_id: uuid.UUID,
    role: str,
    content: str,
    context: dict | None = None,
) -> Message:
    message = Message(
        conversation_id=conversation_id,
        role=role,
        content=content,
        context=context,
    )
    db.add(message)
    # Touch the conversation so the sidebar can order by recency.
    conversation = db.get(Conversation, conversation_id)
    if conversation is not None:
        conversation.updated_at = func.now()
    db.commit()
    db.refresh(message)
    return message


def list_messages(db: Session, conversation_id: uuid.UUID) -> list[Message]:
    stmt = (
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.seq)
    )
    return list(db.scalars(stmt))


def recent_messages(
    db: Session, conversation_id: uuid.UUID, limit: int
) -> list[Message]:
    """Last `limit` messages in chronological order. The LLM never receives an
    unbounded history."""
    stmt = (
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.seq.desc())
        .limit(limit)
    )
    return list(reversed(list(db.scalars(stmt))))


def merge_context(db: Session, message_id: uuid.UUID, patch: dict) -> None:
    """Set keys in a message's `context` without touching the others.

    Done in SQL (`context || patch`), not by reading the dict into Python and
    writing it back. Two writers now share this column — background memory
    extraction marks a reply moments after it is sent, and the customer can
    rate that same reply in those same moments. A read-modify-write erases any
    write that commits between its read and its write-back, so whichever of
    the two landed inside the other's window would silently lose its key. The
    database applies `||` to the row as it is at write time, so there is no
    window.
    """
    db.execute(
        update(Message)
        .where(Message.id == message_id)
        .values(
            context=func.coalesce(Message.context, literal({}, JSONB)).op("||")(
                bindparam("patch", patch, type_=JSONB)
            )
        )
        .execution_options(synchronize_session=False)
    )
    db.commit()
    # An UPDATE issued as SQL bypasses objects this session already holds, so
    # drop them; the next read then sees the merged value.
    db.expire_all()


def remove_context_key(db: Session, message_id: uuid.UUID, key: str) -> None:
    """Delete one key from `context`, atomically, for the same reason."""
    db.execute(
        update(Message)
        .where(Message.id == message_id)
        .values(context=Message.context.op("-")(key))
        .execution_options(synchronize_session=False)
    )
    db.commit()
    db.expire_all()


def mark_memory_extracted(db: Session, message_id: uuid.UUID) -> None:
    """Record that this message's exchange has been considered for memory."""
    merge_context(db, message_id, {MEMORY_EXTRACTED: True})


def get_owned_message(
    db: Session, message_id: uuid.UUID, user_id: uuid.UUID
) -> Message | None:
    """A message, only if it is in a conversation this user owns. Ownership is
    in the query, as with `get_conversation_for_user`."""
    stmt = (
        select(Message)
        .join(Conversation, Conversation.id == Message.conversation_id)
        .where(Message.id == message_id, Conversation.user_id == user_id)
    )
    return db.scalars(stmt).first()


class PendingExchange(NamedTuple):
    """One assistant turn still awaiting memory extraction, with what it needs
    to be retried: the exchange itself and whose memory it belongs in."""

    message_id: uuid.UUID
    user_id: uuid.UUID
    user_message: str
    assistant_message: str


def pending_memory_extractions(
    db: Session, limit: int = 100, outcomes: tuple[str, ...] = ()
) -> list[PendingExchange]:
    """Assistant turns that produced an answer but were never learned from.

    Restricted to `outcomes` — the caller passes the outcomes that represent a
    real exchange — so a deflection, a handover, a failed generation and a
    pleasantry are not retried. Those were never candidates for extraction, so
    their missing flag is correct rather than unfinished.

    A message written before outcomes were recorded has no `outcome` key, which
    puts it outside the filter and leaves it alone. That is the conservative
    direction: re-deriving memories from an exchange we cannot classify is how
    a backfill invents facts.
    """
    if not outcomes:
        return []

    prior = aliased(Message)
    # The customer turn this reply answered: the newest user message before it
    # in the same conversation. Correlated rather than joined, because "the one
    # immediately before" is not something an equijoin can express.
    preceding_user_message = (
        select(prior.content)
        .where(
            prior.conversation_id == Message.conversation_id,
            prior.seq < Message.seq,
            prior.role == "user",
        )
        .order_by(prior.seq.desc())
        .limit(1)
        .correlate(Message)
        .scalar_subquery()
    )

    stmt = (
        select(
            Message.id,
            Conversation.user_id,
            preceding_user_message.label("user_message"),
            Message.content,
        )
        .join(Conversation, Conversation.id == Message.conversation_id)
        .where(
            Message.role == "assistant",
            Message.context[MEMORY_EXTRACTED].astext.is_distinct_from("true"),
            Message.context["outcome"].astext.in_(outcomes),
        )
        .order_by(Message.seq)
        .limit(limit)
    )

    return [
        PendingExchange(
            message_id=row.id,
            user_id=row.user_id,
            user_message=row.user_message,
            assistant_message=row.content,
        )
        for row in db.execute(stmt)
        # A reply with no customer turn before it cannot happen through
        # `/chat`, which always persists the question first — but a hand-edited
        # or partially-restored row could, and there is nothing to extract from
        # half an exchange.
        if row.user_message
    ]
