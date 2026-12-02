"""Verify rejection helpers log stable reason codes and field locations without any content."""

import logging

from pydantic import BaseModel, ConfigDict, ValidationError

from ai_services.observability.diagnostics import field_errors, rejected

LOGGER = logging.getLogger("ai_services.test_rejection")


class Strict(BaseModel):
    """Mimic the strict draft and review contracts that reject unexpected fields."""

    model_config = ConfigDict(extra="forbid", strict=True)
    status: str


def test_rejected_logs_reason_and_context_and_tags_the_error(caplog):
    """Expose a machine-readable reason both in the log and on the raised exception."""
    error = RuntimeError("public message")
    with caplog.at_level(logging.WARNING, logger="ai_services.test_rejection"):
        returned = rejected(LOGGER, "qa.answer_rejected", "quote_not_verbatim", error, claim=2)
    assert returned is error and error.reason == "quote_not_verbatim"
    assert "qa.answer_rejected reason=quote_not_verbatim error_type=RuntimeError claim=2" in (
        caplog.text
    )


def test_field_errors_report_locations_and_types_but_never_values_or_extra_names():
    """Keep model output out of logs, including the model-chosen name of an unexpected field."""
    try:
        Strict.model_validate({"status": 5, "private claim text!": "private-payload"})
    except ValidationError as error:
        summary = field_errors(error)
    assert summary == "<unexpected-field>:extra_forbidden,status:string_type"
    assert "private" not in summary
