"""Define the Flask API routes for conversations and saved user messages."""

from uuid import UUID, uuid4

from flask import Blueprint, abort, current_app, g, jsonify, request, url_for
from pydantic import BaseModel, ValidationError
from werkzeug.exceptions import BadRequest

from ai_services.api.schemas import CreateConversation, CreateMessage, RenameConversation
from ai_services.ingestion.transcripts import extract_uploads
from ai_services.observability.diagnostics import operation
from ai_services.storage.conversations import ConversationStore
from ai_services.storage.ingestion_jobs import IngestionJobs

blueprint = Blueprint("conversations", __name__, url_prefix="/api/conversations")


@blueprint.post("/files/preview")
def preview_files():
    """Validate and extract files for review without creating conversations or saving files."""
    if request.mimetype != "multipart/form-data":
        abort(415, description="Use multipart/form-data with a repeated 'files' field.")
    files = extract_uploads(request.files, request.form)
    return jsonify(files=files)


def store() -> ConversationStore:
    """Resolve the current application's independent persistence store."""
    return current_app.extensions["conversation_store"]


def validated_body(schema: type[BaseModel]) -> BaseModel:
    """Validate JSON without reflecting potentially sensitive request text in errors."""
    payload = request.get_json()
    try:
        return schema.model_validate(payload)
    except ValidationError as error:
        fields = sorted({".".join(map(str, item["loc"])) or "body" for item in error.errors()})
        raise BadRequest(f"Invalid request fields: {', '.join(fields)}.") from error


def pagination_value(name: str, default: int, minimum: int, maximum: int) -> int:
    """Reject malformed, duplicated, or out-of-range pagination parameters."""
    values = request.args.getlist(name)
    if not values:
        return default
    try:
        if len(values) != 1:
            raise ValueError
        value = int(values[0])
        if not minimum <= value <= maximum:
            raise ValueError
        return value
    except ValueError as error:
        raise BadRequest(f"{name} must be one integer between {minimum} and {maximum}.") from error


@blueprint.post("")
def create_conversation():
    """Create a JSON conversation or atomically create one with multipart transcript attachments."""
    if request.mimetype == "multipart/form-data":
        files = extract_uploads(request.files, request.form, allow_title=True, preserve_source=True)
        try:
            body = CreateConversation.model_validate(
                {
                    "title": request.form.get("title", "New conversation"),
                    "sessionid": request.form.get("sessionid"),
                }
            )
        except ValidationError as error:
            raise BadRequest(
                "Use a title with 1–160 characters and a valid sessionid UUID."
            ) from error
        session_id = body.sessionid or str(uuid4())
        require_upload_dependencies(session_id, files)
        with operation(
            current_app.logger, "upload.persist", session_id=session_id, files=len(files)
        ):
            conversation = store().create(body.title, files, session_id=session_id)
        log_accepted_uploads(session_id, conversation["files"])
        current_app.logger.info(
            "Transcript upload extracted and saved files=%s bytes=%s",
            len(files),
            sum(file["sizeBytes"] for file in files),
        )
    else:
        body = validated_body(CreateConversation)
        conversation = store().create(body.title, session_id=body.sessionid)
    response = jsonify(conversation)
    response.status_code = 201
    response.headers["Location"] = url_for(
        "conversations.get_conversation", conversation_id=conversation["id"]
    )
    return response


@blueprint.get("")
def list_conversations():
    """List conversation metadata with bounded pagination."""
    limit = pagination_value("limit", 20, 1, 100)
    offset = pagination_value("offset", 0, 0, 2_147_483_647)
    return jsonify(store().list(limit, offset))


@blueprint.get("/<uuid:conversation_id>")
def get_conversation(conversation_id: UUID):
    """Read one conversation and all saved messages, or return a JSON 404."""
    conversation = store().get(str(conversation_id))
    if conversation is None:
        abort(404, description="Conversation not found.")
    return jsonify(conversation)


@blueprint.patch("/<uuid:conversation_id>")
def rename_conversation(conversation_id: UUID):
    """Rename an existing conversation after validating its new title."""
    body = validated_body(RenameConversation)
    conversation = store().rename(str(conversation_id), body.title)
    if conversation is None:
        abort(404, description="Conversation not found.")
    return jsonify(conversation)


@blueprint.delete("/<uuid:conversation_id>")
def delete_conversation(conversation_id: UUID):
    """Remove a conversation and its messages, returning an empty 204 response."""
    if not store().delete(str(conversation_id)):
        abort(404, description="Conversation not found.")
    return "", 204


@blueprint.post("/<uuid:conversation_id>/messages")
def add_message(conversation_id: UUID):
    """Save legacy user text or answer an explicitly scoped meeting question through the agent."""
    body = validated_body(CreateMessage)
    if body.meetingIds is not None:
        from ai_services.api.qa_errors import public_qa_error

        try:
            answer, replayed = current_app.extensions["qa_service"].ask(
                str(conversation_id), body.requestId, body.content, body.meetingIds
            )
            return jsonify(
                id=body.requestId + "-answer",
                userMessageId=body.requestId,
                requestId=body.requestId,
                conversationId=str(conversation_id),
                role="assistant",
                answer=answer,
                meetingIds=body.meetingIds,
                replayed=replayed,
            ), 200 if replayed else 201
        except Exception as error:  # noqa: BLE001 - This API boundary must sanitize unknown provider payloads.
            public, status = public_qa_error(error)
            current_app.logger.error(
                "qa.route_failed exchange_id=%s error_type=%s error_code=%s",
                body.requestId,
                type(error).__name__,
                public["code"],
            )
            return jsonify(error={**public, "request_id": g.get("request_id", "-")}), status
    message = store().add_message(str(conversation_id), body.content)
    if message is None:
        abort(404, description="Conversation not found.")
    return jsonify(message), 201


@blueprint.post("/<uuid:conversation_id>/files")
def upload_files(conversation_id: UUID):
    """Extract and persist a multipart transcript batch for an existing conversation without inference."""
    if request.mimetype != "multipart/form-data":
        abort(415, description="Use multipart/form-data with a repeated 'files' field.")
    if store().get(str(conversation_id)) is None:
        abort(404, description="Conversation not found.")
    files = extract_uploads(request.files, request.form, preserve_source=True)
    require_upload_dependencies(str(conversation_id), files)
    with operation(
        current_app.logger, "upload.persist", session_id=str(conversation_id), files=len(files)
    ):
        saved = store().add_files(str(conversation_id), files)
    if saved is None:
        abort(404, description="Conversation not found.")
    log_accepted_uploads(str(conversation_id), saved)
    current_app.logger.info(
        "Transcript upload extracted and saved files=%s bytes=%s",
        len(files),
        sum(file["sizeBytes"] for file in files),
    )
    return jsonify(files=saved), 201


@blueprint.get("/<uuid:conversation_id>/files")
def list_files(conversation_id: UUID):
    """List extraction metadata without returning large transcript bodies."""
    files = store().list_files(str(conversation_id))
    if files is None:
        abort(404, description="Conversation not found.")
    return jsonify(files=files)


@blueprint.get("/<uuid:conversation_id>/files/<uuid:file_id>")
def get_file(conversation_id: UUID, file_id: UUID):
    """Return a stored file's extracted text and stable turns within its conversation scope."""
    file = store().get_file(str(conversation_id), str(file_id))
    if file is None:
        abort(404, description="Transcript file not found in this conversation.")
    if request.args.get("revisionId") not in (None, file["revisionId"]) or (
        request.args.get("turnId") is not None
        and not any(turn["id"] == request.args["turnId"] for turn in file["turns"])
    ):
        abort(404, description="The cited transcript revision or turn is unavailable.")
    return jsonify(file)


def require_upload_dependencies(session_id: str, files: list[dict]) -> None:
    """Check new batches before persistence while allowing accepted idempotent requests offline."""
    if store().has_new_uploads(session_id, [file["uploadRequestId"] for file in files]):
        with operation(
            current_app.logger, "upload.preflight", session_id=session_id, files=len(files)
        ):
            current_app.extensions["ingestion_preflight"].require_ready()


def log_accepted_uploads(session_id: str, files: list[dict]) -> None:
    """Identify committed attachments for worker correlation without logging source names or content."""
    for item in files:
        current_app.logger.info(
            "upload.accepted session_id=%s meeting_id=%s upload_request_id=%s ingestion_status=%s bytes=%s turns=%s",
            session_id,
            item["id"],
            item["uploadRequestId"],
            item["ingestionStatus"],
            item["sizeBytes"],
            len(item["turns"]),
        )


@blueprint.get("/<uuid:conversation_id>/files/status")
def file_statuses(conversation_id: UUID):
    """Return authoritative scoped ingestion states without loading transcript bodies."""
    return jsonify(files=IngestionJobs(store()).statuses(str(conversation_id)))


@blueprint.post("/<uuid:conversation_id>/files/<uuid:file_id>/retry")
def retry_ingestion(conversation_id: UUID, file_id: UUID):
    """Explicitly requeue one failed meeting while retaining its original source and stable chunk IDs."""
    jobs = IngestionJobs(store())
    jobs.retry(str(conversation_id), str(file_id))
    status = next(
        item for item in jobs.statuses(str(conversation_id)) if item["id"] == str(file_id)
    )
    return jsonify(file=status), 202
