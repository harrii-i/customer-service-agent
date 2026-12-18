"""The customer's rating of an assistant reply.

Stored in `messages.context` beside `outcome`, so it costs no migration and is
read back with the message it belongs to. It is the only signal this system
has about whether an *answer* was any good — the evaluation harness measures
retrieval, and Gemini is stubbed in tests, so answer text is otherwise
unmeasured.
"""

import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.auth.dependencies import get_current_user
from app.database.connection import get_db
from app.database.models import User
from app.database.repositories import messages as message_repo
from app.schemas import FeedbackOut, FeedbackRequest

logger = logging.getLogger("csam.feedback")

router = APIRouter(prefix="/messages", tags=["feedback"])


@router.put("/{message_id}/feedback", response_model=FeedbackOut)
def rate_message(
    message_id: uuid.UUID,
    payload: FeedbackRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> FeedbackOut:
    """Set, replace or clear the rating on one of the AI agent's replies.

    PUT, because it is idempotent: clicking the same thumb twice leaves one
    rating, not two.
    """
    message = message_repo.get_owned_message(db, message_id, current_user.id)
    if message is None:
        # Same 404 for "no such message" and "not yours".
        raise HTTPException(status_code=404, detail="Message not found")
    if message.role != "assistant":
        # The customer's own words and a human agent's reply are not what this
        # measures. Rating a person is a different feature with different
        # consequences, and should not arrive by accident.
        raise HTTPException(
            status_code=400, detail="Only the assistant's replies can be rated"
        )

    if payload.rating is None:
        message_repo.remove_context_key(db, message_id, message_repo.FEEDBACK)
        comment = None
    else:
        comment = (payload.comment or "").strip() or None
        message_repo.merge_context(
            db,
            message_id,
            {message_repo.FEEDBACK: {"rating": payload.rating, "comment": comment}},
        )

    # The rating is logged; the comment is customer text and is not.
    logger.info(
        "feedback message_id=%s rating=%s has_comment=%s",
        message_id,
        payload.rating,
        comment is not None,
    )
    return FeedbackOut(message_id=message_id, rating=payload.rating, comment=comment)
