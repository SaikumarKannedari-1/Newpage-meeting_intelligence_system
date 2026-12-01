"""Persist conversations and their user messages with request-scoped transactions."""

from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import ForeignKey, String, Text, create_engine, event, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import StaticPool


def utc_timestamp() -> str:
    """Return a sortable UTC timestamp with an explicit timezone marker."""
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


class Base(DeclarativeBase):
    """Hold the conversation tables' shared SQLAlchemy metadata."""


class Conversation(Base):
    """Represent a named conversation independently of any inference provider."""

    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    title: Mapped[str] = mapped_column(String(160))
    created_at: Mapped[str] = mapped_column(String(32), index=True)
    updated_at: Mapped[str] = mapped_column(String(32))

    def as_dict(self) -> dict:
        """Serialize metadata using the frontend's camelCase field convention."""
        return {
            "id": self.id,
            "title": self.title,
            "createdAt": self.created_at,
            "updatedAt": self.updated_at,
        }


class Message(Base):
    """Store literal user content belonging to exactly one conversation."""

    __tablename__ = "conversation_messages"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), index=True
    )
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(String(32))

    def as_dict(self) -> dict:
        """Expose saved user text without fabricating an assistant response."""
        return {
            "id": self.id,
            "conversationId": self.conversation_id,
            "role": "user",
            "content": self.content,
            "createdAt": self.created_at,
        }


class ConversationStore:
    """Own the database engine while opening a fresh session for each operation."""

    def __init__(self, database_url: str):
        """Create the initial tables and enable cascading deletes for SQLite."""
        options = {}
        if database_url in {"sqlite://", "sqlite:///:memory:"}:
            options = {"poolclass": StaticPool, "connect_args": {"check_same_thread": False}}
        self.engine = create_engine(database_url, **options)
        if self.engine.dialect.name == "sqlite":
            event.listen(self.engine, "connect", self._configure_sqlite)
        Base.metadata.create_all(self.engine)

    @staticmethod
    def _configure_sqlite(connection, connection_record) -> None:
        """Enforce foreign keys so deleting a conversation also deletes its messages."""
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    def create(self, title: str) -> dict:
        """Persist and return a new conversation with an empty message history."""
        timestamp = utc_timestamp()
        with Session(self.engine) as session, session.begin():
            conversation = Conversation(
                id=str(uuid4()), title=title, created_at=timestamp, updated_at=timestamp
            )
            session.add(conversation)
            return {**conversation.as_dict(), "messages": []}

    def list(self, limit: int, offset: int) -> dict:
        """Return a stable, paginated list of conversation metadata, newest first."""
        with Session(self.engine) as session:
            statement = (
                select(Conversation)
                .order_by(Conversation.created_at.desc(), Conversation.id.desc())
                .limit(limit)
                .offset(offset)
            )
            conversations = session.scalars(statement).all()
            total = session.scalar(select(func.count()).select_from(Conversation))
            return {
                "conversations": [conversation.as_dict() for conversation in conversations],
                "total": total,
                "limit": limit,
                "offset": offset,
            }

    def get(self, conversation_id: str) -> dict | None:
        """Read one conversation and its chronologically ordered message history."""
        with Session(self.engine) as session:
            conversation = session.get(Conversation, conversation_id)
            if conversation is None:
                return None
            statement = (
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.created_at, Message.id)
            )
            return {
                **conversation.as_dict(),
                "messages": [message.as_dict() for message in session.scalars(statement)],
            }

    def rename(self, conversation_id: str, title: str) -> dict | None:
        """Change the title without modifying the saved message history."""
        with Session(self.engine) as session, session.begin():
            conversation = session.get(Conversation, conversation_id)
            if conversation is None:
                return None
            conversation.title = title
            conversation.updated_at = utc_timestamp()
            return conversation.as_dict()

    def delete(self, conversation_id: str) -> bool:
        """Delete one conversation and cascade deletion to its associated messages."""
        with Session(self.engine) as session, session.begin():
            conversation = session.get(Conversation, conversation_id)
            if conversation is None:
                return False
            session.delete(conversation)
            return True

    def add_message(self, conversation_id: str, content: str) -> dict | None:
        """Append user text and update the parent timestamp in a single transaction."""
        with Session(self.engine) as session, session.begin():
            conversation = session.get(Conversation, conversation_id)
            if conversation is None:
                return None
            timestamp = utc_timestamp()
            message = Message(
                id=str(uuid4()),
                conversation_id=conversation_id,
                content=content,
                created_at=timestamp,
            )
            session.add(message)
            conversation.updated_at = timestamp
            return message.as_dict()
