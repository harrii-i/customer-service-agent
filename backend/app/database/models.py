"""SQLAlchemy models: users, conversations, messages, handoffs.

These hold *structured application data only*. Long-term semantic memory lives
in ChromaDB, and LangGraph checkpoint state lives in its own tables managed by
the LangGraph PostgreSQL checkpointer. Three separate concerns.
"""

import uuid
from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    String,
    Text,
    false,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


def _uuid_pk() -> Mapped[uuid.UUID]:
    return mapped_column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)


class User(Base):
    """An authenticated account.

    There is exactly one user table. The MVP's browser-generated id is gone:
    identity now comes from a signed-in account, and `id` is what every
    conversation, message and ChromaDB memory is partitioned by.
    """

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = _uuid_pk()
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    # Stored lower-cased so the unique index *is* the case-insensitive
    # uniqueness rule. Enforcing it only in Python would let two accounts
    # race past the check and both land.
    email: Mapped[str] = mapped_column(String(320), nullable=False, unique=True)
    # Argon2id digest. Never a password, never returned by any endpoint.
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    # A support agent: may read and answer conversations that have been
    # handed to a human, and nothing else beyond what a customer can do.
    # There is no endpoint that sets it — `scripts/make_staff.py` is the only
    # way in, so an account can never grant itself this.
    is_staff: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    conversations: Mapped[list["Conversation"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[uuid.UUID] = _uuid_pk()
    user_id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    title: Mapped[str | None] = mapped_column(String(200), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    user: Mapped[User] = relationship(back_populates="conversations")
    messages: Mapped[list["Message"]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.seq",
    )


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[uuid.UUID] = _uuid_pk()
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    # The ordering key for a transcript. `created_at` is not a total order:
    # PostgreSQL's now() is the *transaction* timestamp, so two messages
    # written in one transaction share it exactly — and the primary key is a
    # random UUID, so tie-breaking on it would shuffle the conversation. A
    # database-assigned identity is monotonic regardless of how writes are
    # batched, which matters once LangGraph owns the write path.
    seq: Mapped[int] = mapped_column(
        BigInteger, Identity(), nullable=False, unique=True
    )
    # "user" (the customer) | "assistant" (the AI agent) | "agent" (a human
    # support agent, writing through a handoff).
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    # What the agent actually used to produce this message: the memories it
    # recalled and the documents it cited. Stored with the message so the UI
    # shows the same thing after a reload as it did when the reply arrived —
    # a badge that vanishes on refresh is a bug, not a detail. Null for user
    # messages and for assistant messages written before this existed.
    context: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    conversation: Mapped[Conversation] = relationship(back_populates="messages")


class Handoff(Base):
    """A conversation the AI agent has handed to a human.

    Created by `/chat` at the moment of escalation, so the handover reply the
    customer sees is backed by something a person will actually find. While
    one is open the agent stops answering that conversation: the customer's
    messages are recorded and wait for the human.

    Status is derived, not stored — `resolved_at` set means resolved,
    otherwise `claimed_by` set means a person has it, otherwise it is waiting.
    A separate status column could disagree with the columns it summarises.
    """

    __tablename__ = "handoffs"

    id: Mapped[uuid.UUID] = _uuid_pk()
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    # Why the agent gave up, for the person picking it up. Written by code,
    # never by the customer.
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    # SET NULL rather than CASCADE: removing a staff account must put its
    # handoffs back in the queue, not delete the record that they happened.
    claimed_by: Mapped[uuid.UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    claimed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    resolved_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    resolved_by: Mapped[uuid.UUID | None] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )

    conversation: Mapped[Conversation] = relationship()
    agent: Mapped[User | None] = relationship(foreign_keys=[claimed_by])

    __table_args__ = (
        # At most one open handoff per conversation, enforced by the database.
        # The conversation lock already makes a second one unreachable through
        # `/chat`; this makes it impossible.
        Index(
            "uq_handoffs_one_open_per_conversation",
            "conversation_id",
            unique=True,
            postgresql_where=text("resolved_at IS NULL"),
        ),
    )
