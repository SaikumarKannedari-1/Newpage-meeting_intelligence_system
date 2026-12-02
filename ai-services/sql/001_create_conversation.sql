CREATE TABLE conversation (
    id                TEXT NOT NULL PRIMARY KEY,
    sessionid         TEXT NOT NULL,
    tenantid          TEXT NOT NULL,
    entityid          TEXT NOT NULL,
    entitytype        TEXT,
    optionsid         TEXT,
    input             TEXT,
    output            TEXT,
    metadata          TEXT CHECK (metadata IS NULL OR json_valid(metadata)),
    conversation_type TEXT,

    created_by        TEXT NOT NULL,
    updated_by        TEXT NOT NULL,
    created_date      TEXT NOT NULL DEFAULT
                      (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_date      TEXT NOT NULL DEFAULT
                      (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),

    is_active_data    BOOLEAN NOT NULL DEFAULT TRUE
                      CHECK (is_active_data IN (TRUE, FALSE))
);

CREATE INDEX idx_conversation_available_history
    ON conversation (tenantid, sessionid, created_date)
    WHERE is_active_data = TRUE;
