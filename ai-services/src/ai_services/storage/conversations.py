"""Persist conversations and their user messages with request-scoped transactions."""

import json
from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import ForeignKey, Integer, String, Text, create_engine, event, func, select, update
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import StaticPool
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from ai_services.ingestion.transcripts import MAX_FILES, MAX_TOTAL_BYTES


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


class TranscriptFile(Base):
    """Persist extracted text and stable turn IDs belonging to an existing API conversation."""

    __tablename__ = "conversation_files"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), index=True
    )
    filename: Mapped[str] = mapped_column(Text)
    size_bytes: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    title: Mapped[str] = mapped_column(String(160))
    date: Mapped[str] = mapped_column(String(10))
    turns_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[str] = mapped_column(String(32))

    def as_dict(self, include_text: bool = True) -> dict:
        """Expose extraction results while keeping list responses lightweight."""
        result = {
            "id": self.id,
            "conversationId": self.conversation_id,
            "filename": self.filename,
            "sizeBytes": self.size_bytes,
            "title": self.title,
            "date": self.date,
            "revisionId": f"{self.id}-r1",
            "createdAt": self.created_at,
            "extractionStatus": "extracted",
            "searchStatus": "preview",
        }
        if include_text:
            result.update(text=self.text, turns=json.loads(self.turns_json))
        return result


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

    def create(self, title: str, files: list[dict] | None = None) -> dict:
        """Persist and return a new conversation with an empty message history."""
        timestamp = utc_timestamp()
        with Session(self.engine) as session, session.begin():
            conversation = Conversation(
                id=str(uuid4()), title=title, created_at=timestamp, updated_at=timestamp
            )
            session.add(conversation)
            result = {**conversation.as_dict(), "messages": []}
            if files:
                session.flush()
                result["files"] = self._store_files(session, conversation.id, files)
            return result

    @staticmethod
    def _store_files(session: Session, conversation_id: str, files: list[dict]) -> list[dict]:
        """Insert a validated batch atomically and retain its extracted speaker-turn identities."""
        rows = []
        for item in files:
            row = TranscriptFile(
                id=item["id"],
                conversation_id=conversation_id,
                filename=item["filename"],
                size_bytes=item["sizeBytes"],
                text=item["text"],
                title=item["title"],
                date=item["date"],
                turns_json=json.dumps(item["turns"], ensure_ascii=False),
                created_at=utc_timestamp(),
            )
            session.add(row)
            rows.append(row.as_dict())
        return rows

    def add_files(self, conversation_id: str, files: list[dict]) -> list[dict] | None:
        """Enforce cumulative limits inside the same write transaction that saves the batch."""
        with Session(self.engine) as session, session.begin():
            # Acquire the parent write lock before counting files to serialize concurrent uploads.
            changed = session.execute(
                update(Conversation)
                .where(Conversation.id == conversation_id)
                .values(updated_at=utc_timestamp())
            )
            if changed.rowcount == 0:
                return None
            count, size = session.execute(
                select(func.count(), func.coalesce(func.sum(TranscriptFile.size_bytes), 0)).where(
                    TranscriptFile.conversation_id == conversation_id
                )
            ).one()
            if count + len(files) > MAX_FILES:
                raise BadRequest(
                    "A conversation can contain at most 10 files, including previous uploads."
                )
            if size + sum(item["sizeBytes"] for item in files) > MAX_TOTAL_BYTES:
                raise RequestEntityTooLarge(
                    "A conversation can contain at most 15 MB of files, including previous uploads."
                )
            return self._store_files(session, conversation_id, files)

    def list_files(self, conversation_id: str) -> list[dict] | None:
        """Return extraction metadata only for files in the requested conversation."""
        with Session(self.engine) as session:
            if session.get(Conversation, conversation_id) is None:
                return None
            rows = session.scalars(
                select(TranscriptFile)
                .where(TranscriptFile.conversation_id == conversation_id)
                .order_by(TranscriptFile.created_at, TranscriptFile.id)
            )
            return [row.as_dict(include_text=False) for row in rows]

    def get_file(self, conversation_id: str, file_id: str) -> dict | None:
        """Retrieve full extracted text only when the file belongs to the requested conversation."""
        with Session(self.engine) as session:
            row = session.get(TranscriptFile, file_id)
            return row.as_dict() if row and row.conversation_id == conversation_id else None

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
