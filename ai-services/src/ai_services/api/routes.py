"""Define the Flask API routes for conversations and saved user messages."""

from uuid import UUID

from flask import Blueprint, abort, current_app, jsonify, request, url_for
from pydantic import BaseModel, ValidationError
from werkzeug.exceptions import BadRequest

from ai_services.api.schemas import CreateConversation, CreateMessage, RenameConversation
from ai_services.ingestion.transcripts import extract_uploads
from ai_services.storage.conversations import ConversationStore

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
        files = extract_uploads(request.files, request.form, allow_title=True)
        try:
            body = CreateConversation.model_validate(
                {"title": request.form.get("title", "New conversation")}
            )
        except ValidationError as error:
            raise BadRequest("title must contain 1–160 characters.") from error
        conversation = store().create(body.title, files)
        current_app.logger.info(
            "Transcript upload extracted and saved files=%s bytes=%s",
            len(files),
            sum(file["sizeBytes"] for file in files),
        )
    else:
        body = validated_body(CreateConversation)
        conversation = store().create(body.title)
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
    """Store one user message without generating or queuing an assistant response."""
    body = validated_body(CreateMessage)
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
    files = extract_uploads(request.files, request.form)
    saved = store().add_files(str(conversation_id), files)
    if saved is None:
        abort(404, description="Conversation not found.")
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
    return jsonify(file)
