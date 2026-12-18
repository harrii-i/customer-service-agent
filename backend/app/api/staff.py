"""The support inbox: conversations the AI agent has handed to a human.

Every route requires a staff account (`require_staff`), and a staff account
reaches a customer's conversation *only through a handoff*. There is no route
here that takes a conversation id or a user id: a support agent can read what
has been escalated to them, not browse every customer's history.

Replies and resolution take the same per-conversation lock `/chat` does, so a
support agent's message cannot interleave with a customer turn that is midway
through being written, and resolving cannot slip in between a customer's
message being recorded and the AI agent deciding whether to answer it.
"""

import logging
import uuid
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.auth.dependencies import require_staff
from app.config import get_settings
from app.database.connection import get_db
from app.database.models import Handoff, User
from app.database.repositories import handoffs as handoff_repo
from app.database.repositories import messages as message_repo
from app.locks import conversation_locks
from app.memory import store
from app.schemas import (
    CustomerOut,
    HandoffDetail,
    HandoffOut,
    MemoryOut,
    MessageOut,
    StaffReply,
)

logger = logging.getLogger("csam.staff")

settings = get_settings()

router = APIRouter(prefix="/staff", tags=["staff"])

NOT_FOUND = HTTPException(status_code=404, detail="Handoff not found")
RESOLVED = HTTPException(
    status_code=status.HTTP_409_CONFLICT, detail="This handoff has been resolved"
)
TAKEN = HTTPException(
    status_code=status.HTTP_409_CONFLICT,
    detail="Another agent is handling this conversation",
)
BUSY = HTTPException(
    status_code=status.HTTP_409_CONFLICT,
    detail="The customer is sending a message right now. Try again in a moment.",
)


def _claim_or_raise(db: Session, handoff_id: uuid.UUID, staff_id: uuid.UUID) -> None:
    """Claim it, or say precisely why not. The conditional UPDATE fails for two
    different reasons — someone else holds it, or it was resolved since it was
    read — and the support agent needs to know which."""
    if handoff_repo.claim(db, handoff_id, staff_id):
        return
    db.expire_all()
    current = handoff_repo.get(db, handoff_id)
    if current is None:
        raise NOT_FOUND
    raise RESOLVED if current.resolved_at is not None else TAKEN


def _out(
    handoff: Handoff, last_message_at=None, last_message_role: str | None = None
) -> dict:
    conversation = handoff.conversation
    customer = conversation.user
    return {
        "id": handoff.id,
        "conversation_id": handoff.conversation_id,
        "conversation_title": conversation.title,
        "customer": CustomerOut(id=customer.id, name=customer.name, email=customer.email),
        "status": handoff_repo.status_of(handoff),
        "reason": handoff.reason,
        "agent_id": handoff.claimed_by,
        "agent_name": handoff.agent.name if handoff.agent else None,
        "created_at": handoff.created_at,
        "claimed_at": handoff.claimed_at,
        "resolved_at": handoff.resolved_at,
        "last_message_at": last_message_at,
        # Whether a human owes this customer a reply: open, and nobody from
        # support has spoken since. Not "the customer spoke last" — straight
        # after escalation the last message is the AI's handover reply, and
        # that customer is the one most plainly waiting.
        "awaiting_reply": (
            handoff.resolved_at is None
            and last_message_role is not None
            and last_message_role != "agent"
        ),
    }


def _detail(db: Session, handoff_id: uuid.UUID) -> HandoffDetail:
    handoff = handoff_repo.get(db, handoff_id)
    if handoff is None:
        raise NOT_FOUND
    messages = message_repo.list_messages(db, handoff.conversation_id)
    last = messages[-1] if messages else None
    return HandoffDetail(
        **_out(
            handoff,
            last.created_at if last else None,
            last.role if last else None,
        ),
        messages=[MessageOut.from_model(m) for m in messages],
        memories=[
            MemoryOut(id=m["id"], content=m["content"], type=m["type"])
            for m in store.all_for_user(str(handoff.conversation.user_id))
        ],
    )


@router.get("/handoffs", response_model=list[HandoffOut])
def list_handoffs(
    state: Literal["open", "resolved"] = Query("open"),
    db: Session = Depends(get_db),
    staff: User = Depends(require_staff),
) -> list[HandoffOut]:
    return [
        HandoffOut(**_out(row.handoff, row.last_message_at, row.last_message_role))
        for row in handoff_repo.list_handoffs(db, resolved=state == "resolved")
    ]


@router.get("/handoffs/{handoff_id}", response_model=HandoffDetail)
def get_handoff(
    handoff_id: uuid.UUID,
    db: Session = Depends(get_db),
    staff: User = Depends(require_staff),
) -> HandoffDetail:
    return _detail(db, handoff_id)


@router.post("/handoffs/{handoff_id}/claim", response_model=HandoffDetail)
def claim_handoff(
    handoff_id: uuid.UUID,
    db: Session = Depends(get_db),
    staff: User = Depends(require_staff),
) -> HandoffDetail:
    if handoff_repo.get(db, handoff_id) is None:
        raise NOT_FOUND
    _claim_or_raise(db, handoff_id, staff.id)
    logger.info("handoff_claimed handoff_id=%s staff_id=%s", handoff_id, staff.id)
    db.expire_all()
    return _detail(db, handoff_id)


@router.post("/handoffs/{handoff_id}/messages", response_model=HandoffDetail)
def reply(
    handoff_id: uuid.UUID,
    payload: StaffReply,
    db: Session = Depends(get_db),
    staff: User = Depends(require_staff),
) -> HandoffDetail:
    """Answer the customer. Replying to an unclaimed handoff claims it — the
    person who answers is, by any sensible reading, the one handling it."""
    text = payload.message.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    if len(text) > settings.max_message_chars:
        raise HTTPException(
            status_code=400,
            detail=f"Message cannot exceed {settings.max_message_chars} characters",
        )

    handoff = handoff_repo.get(db, handoff_id)
    if handoff is None:
        raise NOT_FOUND

    with conversation_locks.acquire(handoff.conversation_id) as acquired:
        if not acquired:
            raise BUSY
        _claim_or_raise(db, handoff_id, staff.id)
        message_repo.add_message(
            db,
            handoff.conversation_id,
            "agent",
            text,
            # The name is copied onto the message rather than joined at read
            # time, so the transcript keeps saying who wrote it even if that
            # staff account is later renamed or removed.
            context={"author": staff.name, "author_id": str(staff.id)},
        )

    logger.info("handoff_reply handoff_id=%s staff_id=%s", handoff_id, staff.id)
    db.expire_all()
    return _detail(db, handoff_id)


@router.post("/handoffs/{handoff_id}/resolve", response_model=HandoffDetail)
def resolve_handoff(
    handoff_id: uuid.UUID,
    db: Session = Depends(get_db),
    staff: User = Depends(require_staff),
) -> HandoffDetail:
    """Close it and give the conversation back to the AI agent.

    Any staff member may resolve, not only the one who claimed it — a shift
    ends, and an abandoned handoff that nobody else is allowed to close would
    keep the AI agent silent in that conversation forever.
    """
    handoff = handoff_repo.get(db, handoff_id)
    if handoff is None:
        raise NOT_FOUND

    with conversation_locks.acquire(handoff.conversation_id) as acquired:
        if not acquired:
            raise BUSY
        if not handoff_repo.resolve(db, handoff_id, staff.id):
            raise RESOLVED

    logger.info("handoff_resolved handoff_id=%s staff_id=%s", handoff_id, staff.id)
    db.expire_all()
    return _detail(db, handoff_id)
