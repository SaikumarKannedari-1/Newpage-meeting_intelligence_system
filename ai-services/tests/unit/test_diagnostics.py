"""Test safe native-error classification and exclusion of SQLAlchemy statements and parameters."""

import logging
import sqlite3

import pytest
from sqlalchemy.exc import OperationalError

from ai_services.observability.diagnostics import diagnose, log_failure


@pytest.mark.parametrize(
    "code,expected",
    [
        (sqlite3.SQLITE_BUSY, "sqlite_busy"),
        (sqlite3.SQLITE_LOCKED, "sqlite_busy"),
        (sqlite3.SQLITE_CANTOPEN, "sqlite_cantopen"),
        (sqlite3.SQLITE_READONLY, "sqlite_readonly"),
        (sqlite3.SQLITE_FULL, "sqlite_full"),
        (sqlite3.SQLITE_CORRUPT, "sqlite_corrupt"),
        (sqlite3.SQLITE_CONSTRAINT, "sqlite_constraint"),
        (sqlite3.SQLITE_IOERR, "sqlite_io"),
    ],
)
def test_native_sqlite_codes_survive_sqlalchemy_wrapping(code, expected):
    """Use driver error identity rather than unsafe stringification of a wrapped SQL query."""
    original = sqlite3.OperationalError("private driver input")
    original.sqlite_errorcode = code
    original.sqlite_errorname = "SQLITE_TEST"
    error = OperationalError("SELECT private_sql", {"private_key": "private-value"}, original)
    detail = diagnose(error)
    assert detail.code == expected
    assert detail.sqlite_code == code
    assert "private" not in detail.reason + detail.action


def test_unknown_exception_logs_locations_without_messages_or_values(caplog):
    """Never dump raw tracebacks, SQL parameters or arbitrary exception messages for diagnostics."""
    try:
        raise OperationalError(
            "SELECT private_sql",
            {"secret": "private-key"},
            sqlite3.OperationalError("private-message"),
        )
    except OperationalError as error:
        log_failure(
            logging.getLogger("ai_services.tests"), "test.failed", error, operation="safe_operation"
        )
    assert "location=" in caplog.text
    assert "test_unknown_exception_logs_locations" in caplog.text
    assert (
        "private_sql" not in caplog.text
        and "private-key" not in caplog.text
        and "private-message" not in caplog.text
    )
