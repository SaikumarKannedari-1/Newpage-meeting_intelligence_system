"""Prepare immutable scoped meeting sources for indexing without changing ingestion status."""

from io import BytesIO

from werkzeug.datastructures import FileStorage
from werkzeug.exceptions import NotFound

from ai_services.guardrails.privacy import TextMasker, build_masker
from ai_services.ingestion.chunking import PreparedChunk, prepare_chunks
from ai_services.ingestion.tokenizer import DEFAULT_TOKENIZER_PATH, load_tokenizer
from ai_services.ingestion.transcripts import extract_file
from ai_services.observability.qa_tracing import annotate, observation
from ai_services.storage.conversations import ConversationStore


class PreparationError(ValueError):
    """Expose safe original-source and evidence-preparation errors to durable job status."""


def load_meeting_turns(
    store: ConversationStore,
    session_id: str,
    meeting_id: str,
) -> tuple[list[dict], str]:
    """Load and parse one immutable original after checking its active tenant/session scope."""
    with store._connection() as connection:
        row = connection.execute(
            "SELECT * FROM meeting WHERE tenantid=? AND sessionid=? AND meeting_id=? AND is_active_data=TRUE",
            (store.tenant_id, session_id, meeting_id),
        ).fetchone()
        if row is None or store._session_record(connection, session_id) is None:
            raise NotFound("Active meeting not found in this tenant and session.")
        meeting = dict(row)
    if not meeting["source_key"] or not meeting["source_key"].startswith("sources/"):
        raise PreparationError(
            "This legacy meeting has no original source. Upload the transcript again before indexing."
        )
    try:
        source = store.artifacts.path(meeting["source_key"]).read_bytes()
    except OSError:
        raise PreparationError(
            "The original transcript source is unavailable; restore it before preparing this meeting."
        ) from None
    parsed = extract_file(
        FileStorage(stream=BytesIO(source), filename=meeting["source_filename"]),
        {"title": meeting["meeting_name"]},
        file_id=meeting_id,
    )
    return parsed["turns"], meeting["source_filename"]


def prepare_meeting(
    store: ConversationStore,
    session_id: str,
    meeting_id: str,
    config,
    *,
    masker: TextMasker | None = None,
) -> list[PreparedChunk]:
    """Prepare scoped original turns with content-free traces for the manual indexing interface."""
    with observation("ingestion.load_and_parse"):
        turns, filename = load_meeting_turns(store, session_id, meeting_id)
        annotate(turn_count=len(turns))
    encoding = load_tokenizer(str(config.get("TOKENIZER_PATH") or DEFAULT_TOKENIZER_PATH))
    protector = masker if masker is not None else build_masker(config)
    try:
        with observation("ingestion.prepare_chunks"):
            chunks = prepare_chunks(
                turns,
                meeting_id=meeting_id,
                tenantid=store.tenant_id,
                sessionid=session_id,
                source_filename=filename,
                masker=protector,
                encoding=encoding,
            )
            annotate(chunk_count=len(chunks))
            return chunks
    except ValueError as error:
        raise PreparationError(f"{filename}: {error}") from None
