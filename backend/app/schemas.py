"""Pydantic request/response models.

These are the *only* shapes the frontend ever sees. Internal LangGraph state is
never serialised out of the backend.
"""

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.text import StorableText


class ConversationCreate(BaseModel):
    # No user id: the owner is the authenticated account, never a body field.
    title: StorableText | None = None


class ConversationCreated(BaseModel):
    conversation_id: uuid.UUID


class ConversationSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str | None
    created_at: datetime
    updated_at: datetime


class MemoryOut(BaseModel):
    id: str | None = None
    content: str
    type: str


class SourceOut(BaseModel):
    title: str
    source: str
    snippet: str | None = None


Rating = Literal["up", "down"]


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    # "user" | "assistant" (the AI) | "agent" (a human, through a handoff)
    role: str
    content: str
    created_at: datetime
    # What the agent used for this message. Empty for user messages, and for
    # assistant messages that recalled and cited nothing.
    memories: list[MemoryOut] = Field(default_factory=list)
    sources: list[SourceOut] = Field(default_factory=list)
    # The human who wrote an "agent" message. None for every other role.
    author: str | None = None
    # The customer's rating of an assistant reply, if they gave one.
    feedback: Rating | None = None

    @classmethod
    def from_model(cls, message) -> "MessageOut":
        context = message.context or {}
        feedback = context.get("feedback") or {}
        return cls(
            id=message.id,
            role=message.role,
            content=message.content,
            created_at=message.created_at,
            memories=context.get("memories", []),
            sources=context.get("sources", []),
            author=context.get("author"),
            feedback=feedback.get("rating"),
        )


class HandoffState(BaseModel):
    """What the *customer* is told about a handover in progress: whether a
    person has picked it up, and who. Nothing about the queue or other
    customers."""

    status: Literal["waiting", "claimed"]
    agent_name: str | None = None


class ConversationDetail(ConversationSummary):
    messages: list[MessageOut]
    # Present while a human has (or is about to have) this conversation. The
    # AI agent does not answer while it is set.
    handoff: HandoffState | None = None


class ChatRequest(BaseModel):
    # No user id: taken from the token, never from the client.
    conversation_id: uuid.UUID
    message: StorableText


class ChatResponse(BaseModel):
    conversation_id: uuid.UUID
    # None when the conversation is with a human: the message was recorded
    # for them, and the AI agent deliberately said nothing.
    message: str | None
    # True when this conversation is now waiting on, or with, a human —
    # either because this turn escalated it, or because it already was.
    handed_off: bool = False
    memory_used: bool = False
    memories: list[MemoryOut] = Field(default_factory=list)
    sources: list[SourceOut] = Field(default_factory=list)


# --- feedback -----------------------------------------------------------------


class FeedbackRequest(BaseModel):
    # None clears a rating — the customer un-clicking a thumb.
    rating: Rating | None
    comment: StorableText | None = Field(default=None, max_length=1000)


class FeedbackOut(BaseModel):
    message_id: uuid.UUID
    rating: Rating | None
    comment: str | None = None


# --- staff --------------------------------------------------------------------


class StaffReply(BaseModel):
    message: StorableText


class CustomerOut(BaseModel):
    id: uuid.UUID
    name: str
    email: str


class HandoffOut(BaseModel):
    id: uuid.UUID
    conversation_id: uuid.UUID
    conversation_title: str | None
    customer: CustomerOut
    status: Literal["waiting", "claimed", "resolved"]
    reason: str
    # Who has it. The id is what a client compares against itself: two staff
    # members can share a name.
    agent_id: uuid.UUID | None
    agent_name: str | None
    created_at: datetime
    claimed_at: datetime | None
    resolved_at: datetime | None
    last_message_at: datetime | None = None
    # True while open and nobody from support has replied since the last
    # customer or AI message — a person owes this customer an answer.
    awaiting_reply: bool = False


class HandoffDetail(HandoffOut):
    messages: list[MessageOut]
    # Everything the AI agent knows about this customer. The handover reply
    # promises the human "will be able to see your account", so they can.
    memories: list[MemoryOut]
