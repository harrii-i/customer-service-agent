"""Handoffs: conversations the AI agent has passed to a human.

Claiming and resolving are single conditional UPDATEs rather than read-then-
write in Python. Two support agents clicking "claim" on the same conversation
at the same moment is the ordinary case for a shared queue, not an edge case,
and a check-then-set would let both of them believe they had it.
"""

import uuid
from typing import NamedTuple

from sqlalchemy import func, select, true, update
from sqlalchemy.orm import Session, aliased, joinedload

from app.database.models import Conversation, Handoff, Message, User

WAITING = "waiting"
CLAIMED = "claimed"
RESOLVED = "resolved"


def status_of(handoff: Handoff) -> str:
    if handoff.resolved_at is not None:
        return RESOLVED
    if handoff.claimed_by is not None:
        return CLAIMED
    return WAITING


def open_handoff(db: Session, conversation_id: uuid.UUID, reason: str) -> Handoff:
    handoff = Handoff(conversation_id=conversation_id, reason=reason)
    db.add(handoff)
    db.commit()
    db.refresh(handoff)
    return handoff


def open_for_conversation(db: Session, conversation_id: uuid.UUID) -> Handoff | None:
    """The unresolved handoff for this conversation, if any. The partial
    unique index guarantees there is at most one."""
    stmt = (
        select(Handoff)
        .options(joinedload(Handoff.agent))
        .where(
            Handoff.conversation_id == conversation_id,
            Handoff.resolved_at.is_(None),
        )
    )
    return db.scalars(stmt).first()


def get(db: Session, handoff_id: uuid.UUID) -> Handoff | None:
    stmt = (
        select(Handoff)
        .options(
            joinedload(Handoff.agent),
            joinedload(Handoff.conversation).joinedload(Conversation.user),
        )
        .where(Handoff.id == handoff_id)
    )
    return db.scalars(stmt).first()


class QueueRow(NamedTuple):
    handoff: Handoff
    last_message_at: object
    last_message_role: str | None


def list_handoffs(db: Session, resolved: bool, limit: int = 200) -> list[QueueRow]:
    """The queue, with what a support agent needs to triage it: whose it is,
    and whether the customer is the one waiting for a reply.

    Open handoffs are oldest first — the person who has waited longest is
    next. Resolved ones are newest first, because that view is for looking
    back at what just happened.
    """
    latest = aliased(Message)
    last_message = (
        select(latest.created_at, latest.role)
        .where(latest.conversation_id == Handoff.conversation_id)
        .order_by(latest.seq.desc())
        .limit(1)
        .correlate(Handoff)
        .lateral()
    )
    order = Handoff.resolved_at.desc() if resolved else Handoff.created_at.asc()
    stmt = (
        select(Handoff, last_message.c.created_at, last_message.c.role)
        .outerjoin(last_message, true())
        .options(
            joinedload(Handoff.agent),
            joinedload(Handoff.conversation).joinedload(Conversation.user),
        )
        .where(
            Handoff.resolved_at.is_not(None)
            if resolved
            else Handoff.resolved_at.is_(None)
        )
        .order_by(order)
        .limit(limit)
    )
    return [QueueRow(row[0], row[1], row[2]) for row in db.execute(stmt)]


def claim(db: Session, handoff_id: uuid.UUID, staff_id: uuid.UUID) -> bool:
    """Take an unclaimed, unresolved handoff. False if someone else got there
    first or it is already resolved. Claiming one you already hold is a
    no-op that succeeds, so a double-click is harmless."""
    result = db.execute(
        update(Handoff)
        .where(
            Handoff.id == handoff_id,
            Handoff.resolved_at.is_(None),
            (Handoff.claimed_by.is_(None)) | (Handoff.claimed_by == staff_id),
        )
        .values(
            claimed_by=staff_id,
            claimed_at=func.coalesce(Handoff.claimed_at, func.now()),
        )
    )
    db.commit()
    return result.rowcount == 1


def resolve(db: Session, handoff_id: uuid.UUID, staff_id: uuid.UUID) -> bool:
    """Close it and hand the conversation back to the AI agent. False if it
    was already resolved."""
    result = db.execute(
        update(Handoff)
        .where(Handoff.id == handoff_id, Handoff.resolved_at.is_(None))
        .values(resolved_at=func.now(), resolved_by=staff_id)
    )
    db.commit()
    return result.rowcount == 1


def agent_name(db: Session, user_id: uuid.UUID | None) -> str | None:
    if user_id is None:
        return None
    user = db.get(User, user_id)
    return user.name if user else None
