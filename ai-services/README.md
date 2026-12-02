# Meeting Intelligence conversations API

A Flask API for storing conversations and user messages. It makes no LLM calls,
creates no assistant replies, and requires no provider credentials.

## Run locally

From `ai-services/`, using the existing Python 3.12 environment:

```bash
source .venv/bin/activate
PYTHONPATH=src python -m flask --app ai_services.app:create_app run --host 127.0.0.1 --port 5000
```

To install dependencies in a fresh environment:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
```

If Python lacks `ensurepip`, the workspace was originally bootstrapped with the
already available `uv` executable:

```bash
python3.12 -m venv --without-pip .venv
uv pip install --python .venv/bin/python pip
.venv/bin/python -m pip install -r requirements-dev.txt
```

The app reads an optional backend `.env`. With `DATABASE_URL` unset or blank,
SQLAlchemy stores data in `instance/conversations.sqlite3`. Tables are created
on startup. This initial schema has no migration system. The instance directory
and local environment files are ignored by Git.

## Standalone conversation table

`sql/001_create_conversation.sql` contains the supplied `conversation` table and
`idx_conversation_available_history` partial index. It has been applied to the
local `instance/conversations.sqlite3` database, with no seed rows.

This singular table is not wired to the API or SQLAlchemy startup. The existing
routes continue to use `conversations` and `conversation_messages`. Those tables
and their data are preserved. Apply the SQL once when setting up this table in
another SQLite database; rerunning it against an existing table will fail rather
than replace data.

The schema supplies UTC timestamp defaults on insertion. It contains no trigger
to change `updated_date` automatically when a row is updated.

## Endpoints

All routes are defined in `src/ai_services/api/routes.py`. IDs are UUID strings;
timestamps are UTC ISO 8601 strings. This initial API is single-user, without
authentication or meeting scope.

The React frontend calls this API through Vite's `/api` proxy. Run this server on
port 5000 and run `npm run dev` in `FE/` in another terminal. No CORS configuration
is needed for this development flow because browser requests use the frontend origin.
`FE/.env.example` documents the optional `API_PROXY_TARGET` override.

The frontend creates a conversation on its first submitted question or confirmed
upload and appends user messages and TXT files. Synthetic demo answers remain
separate from persistence. New conversation and View as changes start a separate
server thread on the next send or upload. The initial example, selections, and
demo answers are not sent to the API. The frontend stores its history, drafts, and attachments
in browser IndexedDB and resumes the known API conversation ID when restoring a
thread. Arbitrary server history is not listed in the UI. This does not connect
the new standalone `conversation` table to the routes.

| Method | Path | Request / behavior |
| --- | --- | --- |
| POST | `/api/conversations` | `{}` or `{"title":"Pilot review"}`; returns metadata, empty `messages`, and `Location`, status 201 |
| GET | `/api/conversations?limit=20&offset=0` | Newest-first metadata with `conversations`, `total`, `limit`, and `offset` |
| GET | `/api/conversations/{id}` | Metadata plus chronologically ordered `messages` |
| PATCH | `/api/conversations/{id}` | `{"title":"Launch decisions"}`; returns updated metadata |
| DELETE | `/api/conversations/{id}` | Deletes the conversation and its messages; empty response, status 204 |
| POST | `/api/conversations/{id}/messages` | `{"content":"What changed?"}`; saves one user message, status 201 |
| POST | `/api/conversations` | Multipart `files` with optional `title` and `metadata`; atomically creates a conversation with extracted files, status 201 |
| POST | `/api/conversations/{id}/files` | Multipart `files` with optional `metadata`; appends extracted files, status 201 |
| GET | `/api/conversations/{id}/files` | File metadata in `files`, without text or turns |
| GET | `/api/conversations/{id}/files/{file_id}` | Extracted text, stable turns, and metadata for a file in that conversation |

### TXT uploads

Each conversation accepts up to **10 files and 15 MiB (15,728,640 bytes) total**,
including previous upload batches. Files must have a `.txt` extension and contain
UTF-8 text (an optional BOM is accepted). Every nonempty line must contain a
timestamp, speaker, and text, for example:

```text
[09:12] Priya: We agreed to launch the pilot on Friday.
09:13 Ravi — I'll keep the pilot team available.
```

Timestamps accept MM:SS or HH:MM:SS. Repeated timestamps are supported; turns
receive stable IDs derived from their file revision and source line number.
Malformed input returns a filename and line number where possible. All files in
a batch are validated before storage, so a failed batch saves no partial files.

```bash
curl http://127.0.0.1:5000/api/conversations \
  -F 'title=Release review' \
  -F 'files=@meeting.txt' \
  -F 'metadata=[{"title":"Release review","date":"2026-12-02"}]'
```

Repeat `-F 'files=@another.txt'` for multiple files. Optional `metadata` is a JSON
array with one object per file in upload order; objects accept `title` and `date`
(YYYY-MM-DD). Without metadata, the title comes from the filename and the date
defaults to today. Existing conversations use the same multipart fields at
`/api/conversations/{id}/files`, without the conversation-level `title` field.

Upload responses include `files` with `id`, `conversationId`, `revisionId`,
`filename`, `sizeBytes`, `title`, `date`, `createdAt`, `text`, and `turns`. Each turn
contains `id`, `timestamp`, `speaker`, and `text`. Status fields are
`extractionStatus: "extracted"` and `searchStatus: "preview"`: extraction and
storage are available, but indexing, retrieval, and LLM answers are not connected.
Text is stored literally and rendered as plain text.

The startup-created `conversation_files` table stores extracted text and turns
alongside the legacy `conversations` table. Deleting a legacy conversation also
deletes its files. This does not wire the standalone singular `conversation`
table to the API. Restart Flask after updating the code to create the new table.

Multipart requests have a 16 MiB transport cap to accommodate form overhead;
file content is still limited to 15 MiB per conversation. Non-file form data is
limited to 256 KiB. JSON requests retain their separate 64 KiB limit.

Create a conversation:

```bash
curl -i http://127.0.0.1:5000/api/conversations \
  -H 'Content-Type: application/json' \
  -d '{"title":"Pilot review"}'
```

Use its returned `id` to save a message:

```bash
curl http://127.0.0.1:5000/api/conversations/CONVERSATION_ID/messages \
  -H 'Content-Type: application/json' \
  -d '{"content":"What changed about the launch?"}'
```

The saved message contains `id`, `conversationId`, `role: "user"`, `content`, and
`createdAt`. No generated answer is returned. Submitted text is stored literally.

Titles accept 1–160 characters, and messages accept 1–10,000 characters after
trimming surrounding whitespace. Unexpected JSON fields, including client-supplied
`role`, are rejected. JSON bodies are limited to 64 KiB. List pagination accepts
`limit` from 1–100 and nonnegative `offset` up to 2,147,483,647.

Errors use `{"error":{"code":"...","message":"..."}}`: invalid bodies or
pagination return 400, missing resources return 404, incorrect content types return
415, oversized requests return 413, and unavailable storage returns 503. Standard
HTTP errors are also JSON. The app does not expose database details or rejected
message text in error responses.

## Verification

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check src tests
.venv/bin/python -m pip check
```

Tests use temporary SQLite databases and block socket connections. They verify
the CRUD lifecycle, persistence across app instances, message isolation, cascading
deletes, input limits, pagination, recoverable storage errors, UTF-8 extraction,
atomic upload batches, stable turn IDs, conversation-scoped file reads, and
cumulative limits (including concurrent uploads).
