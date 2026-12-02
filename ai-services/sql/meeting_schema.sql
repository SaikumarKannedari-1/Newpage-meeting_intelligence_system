-- Initialize a fresh SQLite database.
BEGIN;
CREATE TABLE meeting (
    meeting_id TEXT NOT NULL PRIMARY KEY,
    tenantid TEXT NOT NULL,
    sessionid TEXT NOT NULL,
    meeting_name TEXT NOT NULL CHECK (length(trim(meeting_name)) > 0),
    meeting_date_time TEXT, -- UTC when supplied by the source
    meeting_duration_seconds INTEGER CHECK (
        meeting_duration_seconds IS NULL OR
        (typeof(meeting_duration_seconds) = 'integer' AND meeting_duration_seconds >= 0)
    ),
    audience TEXT CHECK (audience IS NULL OR CASE WHEN json_valid(audience)
        THEN json_type(audience) = 'array' ELSE FALSE END),
    started_by TEXT,
    stopped_by TEXT,
    source_filename TEXT NOT NULL CHECK (length(trim(source_filename)) > 0),
    source_key TEXT, -- Optional app-managed location for retry after restart
    upload_request_id TEXT NOT NULL,
    ingestion_status TEXT NOT NULL DEFAULT 'pending'
        CHECK (ingestion_status IN ('pending','indexing','ready','failed')),
    created_by TEXT NOT NULL,
    updated_by TEXT NOT NULL,
    created_date TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    updated_date TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    is_active_data BOOLEAN NOT NULL DEFAULT TRUE CHECK (is_active_data IN (TRUE,FALSE)),
    UNIQUE(tenantid, sessionid, upload_request_id)
);
CREATE INDEX idx_meeting_active_session ON meeting(tenantid,sessionid,ingestion_status)
    WHERE is_active_data = TRUE;

CREATE TABLE conversation (
    id TEXT NOT NULL PRIMARY KEY,
    sessionid TEXT NOT NULL,
    tenantid TEXT NOT NULL,
    input TEXT,
    output TEXT,
    conversation_type TEXT,
    created_by TEXT NOT NULL,
    updated_by TEXT NOT NULL,
    created_date TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    updated_date TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    is_active_data BOOLEAN NOT NULL DEFAULT TRUE CHECK (is_active_data IN (TRUE,FALSE))
);
CREATE INDEX idx_conversation_available_history ON conversation(tenantid,sessionid,created_date)
    WHERE is_active_data = TRUE;
COMMIT;
