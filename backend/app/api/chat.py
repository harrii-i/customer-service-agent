import logging
import time
import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.agent import escalation
from app.agent.graph import get_graph
from app.agent.state import AgentContext, initial_state
from app.config import get_settings
from app.database.connection import SessionLocal, get_db
from app.database.models import User
from app.database.repositories import conversations as conversation_repo
from app.database.repositories import handoffs as handoff_repo
from app.database.repositories import messages as message_repo
from app.locks import conversation_locks
from app.memory import ingest
from app.ratelimit import limit_chat
from app.schemas import ChatRequest, ChatResponse

logger = logging.getLogger("csam.chat")

settings = get_settings()

router = APIRouter(tags=["chat"])

# The outcomes that represent a real exchange between the customer and the
# model, and so the only ones worth learning from. The others are excluded
# deliberately, not overlooked: `blocked` and `escalated` are the agent
# declining to answer, `failed` produced no answer at all, and `courtesy`
# carries no durable fact — the extractor is explicitly told to ignore
# greetings and thanks, so paying for a model call to be told so is waste.
# (`unknown` only appears on messages written before outcomes were recorded.)
#
# Note that `blocked` and `escalated` both report `llm_success=True`, so the
# outcome is what has to be checked here, not that flag.
LEARNABLE_OUTCOMES = (escalation.GROUNDED, escalation.UNGROUNDED)


def remember_exchange_later(
    user_id: str,
    user_message: str,
    assistant_message: str,
    message_id: uuid.UUID,
) -> None:
    """Extract and store memories for a turn whose reply has already been sent.

    Runs as a background task, after the response is flushed, so none of its
    cost reaches the customer. It opens its own session: FastAPI closes a
    dependency-provided one before the response goes out, so the request's
    session is long gone by the time this runs.

    Only a successful extraction is marked. An exchange the model could not be
    reached for stays unmarked and is picked up by
    `scripts/backfill_memories.py` — the distinction `extractor.extract` draws
    between "nothing qualified" and "could not run" is what makes that
    possible.
    """
    try:
        result = ingest.remember_exchange(user_id, user_message, assistant_message)
        if not result.attempted:
            logger.warning(
                "memory extraction did not run for message_id=%s; left for retry",
                message_id,
            )
            return
        with SessionLocal() as db:
            message_repo.mark_memory_extracted(db, message_id)
    except Exception:
        # There is no request left to fail, so the only job here is to make
        # sure the failure is visible rather than lost in a background worker.
        logger.exception("background memory extraction failed message_id=%s", message_id)


@router.post("/chat", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    # `limit_chat` depends on `get_current_user` and returns it, so asking for
    # the user is what applies the per-account rate limit. One dependency, and
    # the limit cannot be omitted by someone who only remembers the user.
    current_user: User = Depends(limit_chat),
) -> ChatResponse:
    started = time.perf_counter()

    user_message = payload.message.strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    if len(user_message) > settings.max_message_chars:
        raise HTTPException(
            status_code=400,
            detail=f"Message cannot exceed {settings.max_message_chars} characters",
        )

    conversation = conversation_repo.get_conversation_for_user(
        db, payload.conversation_id, current_user.id
    )
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")

    # One turn of a conversation at a time. A conversation is sequential by
    # nature — each turn answers the one before it — and two concurrent runs
    # would interleave the transcript, race the checkpoint for this thread_id,
    # and each miss the other's outcome when counting a run of ungrounded
    # replies. A duplicate is rejected rather than queued; see `app.locks`.
    with conversation_locks.acquire(conversation.id) as acquired:
        if not acquired:
            logger.info(
                "rejected a concurrent turn conversation_id=%s", conversation.id
            )
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="A reply is already being generated for this conversation.",
            )

        conversation_repo.set_title_if_empty(db, conversation, user_message)
        message_repo.add_message(db, conversation.id, "user", user_message)

        # A human has this conversation. The message is recorded for them and
        # the AI agent says nothing: answering over the top of a person who
        # has been told "a human will pick this up" is exactly the experience
        # the handoff exists to end. Checked inside the lock, so it cannot
        # race the escalation that opens one.
        if handoff_repo.open_for_conversation(db, conversation.id) is not None:
            logger.info(
                "chat_with_human conversation_id=%s user_id=%s latency=%.2fs",
                conversation.id,
                current_user.id,
                time.perf_counter() - started,
            )
            return ChatResponse(
                conversation_id=conversation.id, message=None, handed_off=True
            )

        # --- Run the LangGraph workflow. --------------------------------------
        # The user message is persisted *before* this, so a failed run never
        # loses what the customer typed. History therefore already ends with it.
        #
        # Database reads stay here rather than inside a node: a Session is not
        # serialisable and must never reach graph state. Nodes that need their
        # own I/O (ChromaDB) open it themselves.
        history = message_repo.recent_messages(
            db, conversation.id, settings.history_message_limit
        )
        recent_outcomes = escalation.outcomes_from(history)
        result = get_graph().invoke(
            initial_state(),
            context=AgentContext(
                # The identity handed to the workflow — and therefore to
                # ChromaDB's per-user filter — is the authenticated one.
                user_id=str(current_user.id),
                conversation_id=str(conversation.id),
                user_message=user_message,
                history=[(m.role, m.content) for m in history],
                # Derived from the rows already loaded above, so counting a run
                # of ungrounded replies costs no extra query. It cannot come
                # from the checkpoint: every run is handed a fresh
                # `initial_state()`, so nothing in `AgentState` survives into
                # the next request.
                recent_outcomes=recent_outcomes,
            ),
            # One conversation is one resumable run. The checkpoint records
            # where the workflow got to; the transcript stays in `messages`.
            config={"configurable": {"thread_id": str(conversation.id)}},
        )
        response_text = result["response"]
        llm_success = result["llm_success"]
        # What this turn amounted to, recorded with the reply so the next turn
        # can count consecutive ungrounded answers without guessing. A missing
        # `sources`/`memories` pair has four different causes and they must stay
        # distinguishable — see `agent.escalation`.
        outcome = escalation.classify_outcome(result)
        # The UI must never display memory or sources that do not exist.
        memories = result["memories"]
        sources = result["documents"]
        # ----------------------------------------------------------------------

        # The handover reply promises a person. Record the handoff *before*
        # the reply, so if anything fails in between, the failure is a
        # customer who is in the queue without having been told — not one who
        # was told and is in no queue at all.
        if outcome == escalation.ESCALATED:
            handoff_repo.open_handoff(
                db,
                conversation.id,
                reason=(
                    f"{escalation.consecutive_ungrounded(recent_outcomes) + 1} "
                    "consecutive replies found nothing in the documentation "
                    "or the customer's history"
                ),
            )

        # The fallback is persisted too, so the stored transcript matches what
        # the customer actually saw on screen. What the agent used is persisted
        # with it, so the UI can show the same provenance after a reload.
        assistant_message = message_repo.add_message(
            db,
            conversation.id,
            "assistant",
            response_text,
            # Always a dict now, where it used to be None whenever nothing was
            # retrieved: the outcome has to be recorded even — especially —
            # when there was no context to show. `MessageOut` reads only
            # `memories` and `sources`, so extra keys change nothing the
            # customer sees.
            context={"outcome": outcome, "memories": memories, "sources": sources},
        )

    # Remembering happens after the reply has been sent, not before. It is a
    # side effect of the conversation, it cannot change the answer the customer
    # is already owed, and it costs a further Gemini call — so it is scheduled
    # here rather than run as a graph node. Scheduled outside the lock: the turn
    # is finished, and holding a conversation's mutex through a background task
    # would make the next turn wait on work that has nothing to do with it.
    if outcome in LEARNABLE_OUTCOMES:
        background_tasks.add_task(
            remember_exchange_later,
            user_id=str(current_user.id),
            user_message=user_message,
            assistant_message=response_text,
            message_id=assistant_message.id,
        )

    # Structured observability. Message contents are deliberately not logged.
    logger.info(
        "chat_completed conversation_id=%s user_id=%s memories=%d documents=%d "
        "llm_success=%s outcome=%s latency=%.2fs",
        conversation.id,
        current_user.id,
        len(memories),
        len(sources),
        llm_success,
        outcome,
        time.perf_counter() - started,
    )

    return ChatResponse(
        conversation_id=conversation.id,
        message=response_text,
        handed_off=outcome == escalation.ESCALATED,
        memory_used=bool(memories),
        memories=memories,
        sources=sources,
    )
