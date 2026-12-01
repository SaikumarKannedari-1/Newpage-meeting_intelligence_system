"""Define the Flask API routes for conversations and saved user messages."""

from uuid import UUID

from flask import Blueprint, abort, current_app, jsonify, request, url_for
from pydantic import BaseModel, ValidationError
from werkzeug.exceptions import BadRequest

from ai_services.api.schemas import CreateConversation, CreateMessage, RenameConversation
from ai_services.storage.conversations import ConversationStore

blueprint = Blueprint("conversations", __name__, url_prefix="/api/conversations")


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
    """Create an empty conversation and return its canonical resource location."""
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
