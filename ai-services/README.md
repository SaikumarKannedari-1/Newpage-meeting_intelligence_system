# Meeting Intelligence conversations API

A Flask API for conversations/uploads plus a SQLite-backed LangGraph ingestion
worker. Ingestion uses server-side OpenAI embeddings and Milvus/Zilliz; Q&A and
chat-model calls remain separate future work.

## Run locally

From `ai-services/`, using the existing Python 3.12 environment:

```bash
.venv/bin/python scripts/run_backend.py
```

This one command starts and supervises the Flask API and one ingestion worker.
Configure backend credentials and install local preparation assets as described
below first. If you already started Flask and the worker separately, stop both
with Ctrl+C in their terminals before switching to this command. Keep React's
`npm run dev` in its frontend terminal.

### Serving with uvicorn

The same backend can be served like any ASGI app, from `ai-services/`:

```bash
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 5000
```

This starts the Flask API (bridged to ASGI with `a2wsgi` and served from a thread pool) **and** the
ingestion worker, which runs as a child process owned by the server: it starts with the server and
is stopped with SIGTERM when the server stops (the worker finishes its current job, up to
`BACKEND_SHUTDOWN_TIMEOUT` seconds, then is force-killed and recovered on the next start).
`ai_services.main:app` is the real application (`--app-dir src`); `app.main` is a thin shim so the
short form works with no extra flags.

Notes:

- **One worker at a time.** The worker holds a single lock, so use the default of one uvicorn process.
  With `--workers N` every process tries to start a worker; the extras log
  `backend.worker_not_running` and the API keeps serving. For a separate worker, set
  `INGESTION_WORKER_EMBEDDED=false` and run `flask --app ai_services.app:create_app ingestion-worker`.
- **A dead worker is logged, not fatal.** If the child exits, the API keeps serving and the log shows
  `backend.worker_exited` (or `backend.worker_not_running` within 30 s of starting, which usually
  means another worker holds the lock). New uploads stay pending until a worker runs.
- `--reload` works: each reload stops and restarts the worker with the server.
- `scripts/run_backend.py` is unchanged and remains the supervised alternative.
- The API has no authentication. `--host 0.0.0.0` exposes it to your network.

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
SQLite stores records in `instance/conversations.sqlite3`. SQLAlchemy manages the
connection pool; persistence uses parameterized SQLite3 statements. Empty databases
are initialized from the checked-in DDL. Existing incompatible databases are
rejected without modification. The instance directory and local environment
files are ignored by Git.

## Canonical meeting schema

`sql/meeting_schema.sql` is the canonical supplied DDL for the `meeting` and
`conversation` tables and their indexes. It replaces the earlier standalone
conversation DDL. Schema tests now use this file.

The API now uses exactly these two tables. There is no `create_all()` call to
recreate legacy tables. Startup checks table/index definitions, column types,
nullability, defaults, keys, and constraints against the canonical DDL. A mismatch
reports missing/unexpected objects and differing columns or definitions.

The backend workspace currently uses the fixed tenant
`00000000-0000-0000-0000-000000000001` and audit actor `local-user`. Scope is
backend-controlled; the React View as selector is not authentication.

The API chat `id` is the record `sessionid`. Creating an empty chat or uploading
before a question does not insert a fake exchange. Only actual user messages
create `conversation` rows (`input` contains the question, `output` remains NULL).
Uploaded attachments create `meeting` rows with `ingestion_status='pending'` and
the required scope/audit fields. Unknown time, duration, audience, and start/stop
users remain NULL. A user-supplied calendar date is retained in preview metadata;
it is not converted into an invented UTC timestamp.

The supplied SQL has no chat-title or extracted-text columns. Session titles,
empty-chat metadata, and extracted previews live in private, atomically published
JSON files under `<database-stem>.files/`, beside the database. Keys are generated
from backend tenant/record IDs. For new attachments `source_key` references the
original uploaded file, while extraction previews and small upload receipts live
in separate scoped JSON files. Back up the entire directory with the database.
Missing source/preview artifacts return a safe 503.

Ingestion implementation **Step 6 is complete**: read-only dependency validation
guards new uploads. Accepted uploads preserve original
bytes and support scoped, retry-safe file IDs. Migrated legacy extraction-only
attachments remain explicitly marked `originalSourceAvailable=false`; original
files are never reconstructed or falsely claimed. Protected section-aware chunks
can now be embedded, upserted and verified using the explicit `index-transcript`
command below. The separate `ingestion-worker` command now claims pending uploads,
runs the typed LangGraph pipeline, and commits ready/failed status. React polls
authoritative status and offers explicit retry. Q&A/retrieval remains separate.

### Durable uploads and retries

React generates the chat session UUID before its first upload and sends it as
`sessionid` to `POST /api/conversations`. Each selected file has a distinct UUID
`uploadRequestId` in its metadata. React persists the original selected File,
metadata, preview, and IDs in browser IndexedDB **before** the first HTTP attempt.
Closing/reopening the dialog or refreshing after a failed/lost response restores
the same selection and IDs. The draft is cleared after acknowledgment. Drafts
are scoped to the local chat; another identity/chat cannot restore them. A failed
browser-storage write prevents a new HTTP attempt rather than losing retry IDs.

Flask validates the whole batch before writing any files. Complete original files,
previews, and small receipts are staged outside the SQLite write transaction.
Under a SQLite write lock it first resolves the unique key
`(tenantid, sessionid, upload_request_id)`, then charges the 10-file/15 MiB limits
only for new attachments. Identical retries return the existing meeting ID,
turn IDs, and current ingestion status, including when a session is already full.
An HTTP upload retry never resets a failed/ready/indexing meeting to pending.
Concurrent first uploads for the same session/request resolve to one meeting.

New original files are published with private permissions and no-overwrite links
before pending SQL rows are inserted. The application uses server-generated
source paths, never paths from the filename. Validation failures, rejected batches,
and duplicates leave no staged files. Rollback cleanup preserves any files already
referenced by committed records. A process kill during staging/publication may
leave unreferenced files; they are not jobs or visible attachments and should be
reviewed offline rather than deleted while requests may be active.

Reusing an accepted ID with different bytes, filename, or metadata returns 409;
it cannot modify an immutable attachment. Deleted session/attachment IDs return
410 rather than resurrecting records. The same request ID in a different session
is independent. Existing clients may omit IDs for compatibility (the server
generates and returns them); reliable retries require sending the same session
and file request IDs, as React now does.

No new environment variables are required in this step. Original files and retry
receipts are under `<database-stem>.files/` with the existing preview/session data.

### Migrate the legacy database

Stop the API before applying this command from `ai-services/`:

```bash
PYTHONPATH=src .venv/bin/python scripts/migrate_sqlite_schema.py --database instance/conversations.sqlite3
```

Then restart Flask with the run command above. Normal startup never migrates or
resets an existing database automatically. The explicit migration:

- Recognizes the former thread/message/file tables and rejects unknown tables,
  column changes, views, triggers, or a conflicting artifact directory.
- Holds a SQLite write lock, creates a private consistent database backup, and
  stages session/extraction artifacts before replacing the legacy DDL.
- Preserves thread/message/file IDs, real questions, existing answers, timestamps,
  transcript text, turn IDs, titles, and preview dates. Empty chats stay metadata
  files; they do not become conversation rows.
- Archives superseded standalone-exchange fields in JSON and preserves the
  entire original database in its backup. It does not invent missing raw files.
- Verifies row counts, exact schema, and SQLite integrity before committing.
  Failures roll back SQL changes and discard staged artifacts. Re-running against
  an already-current database is a no-op.

The command prints backup location and counts, never message content. The old
`reset_sqlite_schema.py` utility is destructive and is not the migration path for
an existing database. The local development database was migrated on 2026-12-02
after approval, preserving 4 sessions, 7 exchanges, and 1 transcript. Its original
backup is `instance/conversations.backup-20261202T090811Z-acca8efa.sqlite3`.
Flask was restarted on port 5000; its PID is recorded in
`instance/flask-migration.pid` and restart logs are in
`instance/flask-20261202T090811Z.log`. These files remain ignored by Git. Other
installations still need the explicit migration command for a legacy schema.

The schema supplies UTC timestamp defaults on insertion. It contains no trigger
to change `updated_date` automatically when a row is updated.

## Endpoints

All routes are defined in `src/ai_services/api/routes.py`. IDs are UUID strings;
timestamps are UTC ISO 8601 strings. This initial API is single-user, without
authentication. Data access is scoped to the backend workspace tenant and session.

The React frontend calls this API through Vite's `/api` proxy. Run this server on
port 5000 and run `npm run dev` in `FE/` in another terminal. No CORS configuration
is needed for this development flow because browser requests use the frontend origin.
`FE/.env.example` documents the optional `API_PROXY_TARGET` override.

The frontend starts empty and creates a conversation on its first confirmed
upload or submitted question, then appends user messages and transcript files.
New conversation and View as changes start a separate server thread on the next
send or upload. Selections and identity claims are not sent to the API. The
frontend stores its history, drafts, and attachments
in browser IndexedDB and resumes the known API conversation ID when restoring a
thread. Arbitrary server history is not listed in the UI.

| Method | Path | Request / behavior |
| --- | --- | --- |
| POST | `/api/conversations` | `{}` or `{"title":"Pilot review"}`; returns metadata, empty `messages`, and `Location`, status 201 |
| GET | `/api/conversations?limit=20&offset=0` | Newest-first metadata with `conversations`, `total`, `limit`, and `offset` |
| GET | `/api/conversations/{id}` | Metadata plus chronologically ordered `messages` |
| PATCH | `/api/conversations/{id}` | `{"title":"Launch decisions"}`; returns updated metadata |
| DELETE | `/api/conversations/{id}` | Soft-deletes its meeting/exchange rows and hides the session; empty response, status 204 |
| POST | `/api/conversations/{id}/messages` | `{"content":"What changed?"}`; saves one user message, status 201 |
| POST | `/api/conversations` | Multipart `files` with optional `title` and `metadata`; atomically creates a conversation with extracted files, status 201 |
| POST | `/api/conversations/{id}/files` | Multipart `files` with optional `metadata`; appends extracted files, status 201 |
| GET | `/api/conversations/{id}/files` | File metadata in `files`, without text or turns |
| GET | `/api/conversations/{id}/files/{file_id}` | Extracted text, stable turns, and metadata for a file in that conversation |
| POST | `/api/conversations/files/preview` | Multipart `files`; validates and extracts without saving files or creating a conversation, status 200 |

### Transcript uploads

Each conversation accepts up to **10 files and 15 MiB (15,728,640 bytes) total**,
including previous upload batches. Supported formats are `.txt`, `.docx`, and
`.vtt`. A `.vdt` extension is accepted as an alias only for valid WebVTT content;
Teams' standard caption export uses `.vtt`.

TXT files must contain UTF-8 text (an optional BOM is accepted). Every nonempty line must contain a
timestamp, speaker, and text, for example:

```text
[09:12] Priya: We agreed to launch the pilot on Friday.
09:13 Ravi — I'll keep the pilot team available.
```

Timestamps accept MM:SS or HH:MM:SS. Repeated timestamps are supported; turns
receive stable IDs derived from their file revision and source line number.
Malformed input returns a filename and line number where possible. All files in
a batch are validated before storage, so a failed batch saves no partial files.

Teams DOCX exports may include a title/date header followed by speaker/time
paragraphs such as `Alice 0:03` and spoken paragraphs. Inline TXT-style turns
inside a Word document are also accepted. The extractor reads only
`word/document.xml`; it does not unpack files, execute macros, or load external
resources. XML entity declarations are rejected. Document XML is limited to
15 MiB, total archive expansion to 60 MiB, and archive entries to 10,000.

VTT files must start with `WEBVTT` and include valid cue time ranges. Voice tags
such as `<v Alice>Text</v>` supply speaker names. `Alice: Text` captions are also
recognized; cues with no speaker metadata use `Unknown speaker`. Formatting tags
are stripped, entities decoded, and multiline speech preserved as plain text.
Duplicate timestamps retain distinct stable turn IDs.

The frontend previews TXT locally and uses the non-persisting preview endpoint
for Teams files, so Flask must be running to preview DOCX/VTT/VDT. All formats
are revalidated on confirmed upload. No LLM or indexing service is called.

```bash
curl http://127.0.0.1:5000/api/conversations \
  -F 'sessionid=00000000-0000-0000-0000-000000000010' \
  -F 'title=Release review' \
  -F 'files=@meeting.txt' \
  -F 'metadata=[{"uploadRequestId":"00000000-0000-0000-0000-000000000011","title":"Release review","date":"2026-12-02"}]'
```

Repeat `-F 'files=@another.txt'` for multiple files. Optional `metadata` is a JSON
array with one object per file in upload order; objects accept `uploadRequestId`,
`title`, and optional `date` (YYYY-MM-DD). Missing dates remain unknown and are
shown as "Date not specified" rather than defaulting to today. The title falls
back to the filename stem. Additional genuine source metadata can be supplied as
`meetingDateTime` (ISO datetime with timezone, normalized to UTC),
`meetingDurationSeconds` (nonnegative integer), `audience` (JSON array),
`startedBy`, and `stoppedBy`. Unspecified SQL values remain NULL. Existing
conversations use the same multipart fields at
`/api/conversations/{id}/files`, without the conversation-level `title` field.

Upload responses include `files` with `id`, `conversationId`, `revisionId`,
`filename`, `sizeBytes`, `title`, `date`, `createdAt`, `text`, and `turns`. Each turn
contains `id`, `timestamp`, `speaker`, and `text`. Status fields are
`extractionStatus: "extracted"` and `searchStatus: "preview"`: extraction and
storage are available, but indexing, retrieval, and LLM answers are not connected.
Text is stored literally and rendered as plain text.

The canonical `meeting` table stores scope, audit, source-key, and ingestion status.
Extracted text and stable turns live in its JSON preview artifact. Responses also
include `meetingId`, `sessionid`, `ingestionStatus`, `uploadRequestId`, and
`originalSourceAvailable` while preserving frontend
fields. Deleting a session marks both meeting and conversation rows inactive,
updates audit timestamps/users, and retains artifacts for recovery. Inactive
sessions remain hidden after restart and reject new messages.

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
415, oversized requests return 413, changed-payload replays return 409, deleted-ID
replays return 410, and unavailable storage returns 503. Standard
HTTP errors are also JSON. The app does not expose database details or rejected
message text in error responses.

## Zilliz Cloud / Milvus connection

The existing pinned `pymilvus` dependency provides the Zilliz client. Add these
backend-only settings to `ai-services/.env` using `.env.example` as a template:

```dotenv
MILVUS_URI=https://YOUR_CLUSTER_ENDPOINT
MILVUS_TOKEN=
MILVUS_DB_NAME=default
MILVUS_COLLECTION_NAME=meeting_transcript_chunks
MILVUS_EMBEDDING_DIMENSION=1536
MILVUS_TIMEOUT=10
```

Copy the HTTPS cluster endpoint from Zilliz Cloud's connection details. Set
`MILVUS_TOKEN` locally to a Zilliz API key with access to the target database, or
cluster credentials in `username:password` form. Keep credentials out of the URI,
frontend environment, and Git. These parameters follow the
[Zilliz MilvusClient contract](https://docs.zilliz.com/reference/python/python/Client-MilvusClient).

`MILVUS_DB_NAME` selects an existing database; the default is `default`.
`MILVUS_TIMEOUT` is a positive number of seconds up to 60 (default 10), passed
to SDK connection establishment and metadata checks. An HTTPS endpoint without
embedded credentials, query parameters, or a URL path is required. The client
does not create a database or fall back to a local Milvus Lite file.

Check the connection from `ai-services/`:

```bash
source .venv/bin/activate
PYTHONPATH=src python -m flask --app ai_services.app:create_app check-milvus
```

The command connects and lists collection metadata to verify authenticated read
access, prints the database and collection count, then closes its client. Zero
collections is a successful connection. The configured key must permit listing
collections. Missing settings, invalid configuration, or an unavailable cluster
produce a nonzero exit code. Application messages omit credentials, endpoint
values, collection names, and raw provider exception details.

`config/milvus.py` validates settings. `storage/milvus.py` registers a lazy
connection at `app.extensions["milvus"]`; future backend services can access
`current_app.extensions["milvus"].get_client()`. A client is reused across
requests, closed on application cleanup/process shutdown, and reset after a
failed connectivity check so a subsequent check can reconnect.

### Read-only ingestion preflight (Step 3)

Startup logs connectivity, collection compatibility, and ingestion readiness. It
never creates, drops, recreates, or changes a collection or index. Failed checks
leave history, empty-chat creation, and extraction previews available. New
confirmed uploads return HTTP 503 with `error.code=ingestion_not_ready`, a safe
message and an `issues` array before any source or meeting is persisted.
Already accepted upload request IDs remain replayable during an outage. SQLite
still rechecks their scoped identity and immutable content under its write lock.

Required backend settings:

```dotenv
OPENAI_API_KEY=
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
MILVUS_URI=https://YOUR_CLUSTER_ENDPOINT
MILVUS_TOKEN=
MILVUS_DB_NAME=default
MILVUS_COLLECTION_NAME=meeting_transcript_chunks
MILVUS_EMBEDDING_DIMENSION=1536
```

The OpenAI key is checked for presence only; this does not authenticate it or
prove model access. No model call is made. The approved model and dimension are
`text-embedding-3-small` and 1536. Blank dimension uses 1536; a different configured
dimension/model/collection is rejected for ingestion without modifying data.

The actual collection is read through `has_collection`, `describe_collection`,
`list_indexes`, and `describe_index`. Validation compares the checked-in
`config/milvus_schema.py` contract: manual VARCHAR(64) primary `chunk_id`, no
dynamic fields, VARCHAR(36) scope IDs, INT32 `chunk_index`, analyzer-enabled
VARCHAR(16384) `chunk_text`, FLOAT_VECTOR(1536) `dense_vector`, BM25 function
output `sparse_vector`, JSON `meta_data`, and the `transcript_bm25` function.
Both indexes must be finished: dense AUTOINDEX/COSINE and sparse
SPARSE_INVERTED_INDEX/BM25. Mismatches identify the field/parameter and expected
versus actual value. Missing collections are reported, never provisioned.

Run a full read-only check from `ai-services/`:

```bash
PYTHONPATH=src MILVUS_CHECK_ON_STARTUP=false .venv/bin/python -m flask --app ai_services.app:create_app check-ingestion
```

A nonzero exit means configuration, collection compatibility or metadata access
needs attention. `check-milvus` remains a connectivity-only diagnostic and does
not prove ingestion readiness. `MILVUS_CHECK_ON_STARTUP=false` skips startup
checks for maintenance; it **does not disable new-upload checks**. Each new batch
checks current metadata rather than reusing a stale successful result. The old
`ensure_collection` provisioning helper is retained for explicit use only and is
never called by startup, uploads or these commands.

Startup and HTTP upload handling make no embedding requests or chunk upserts.
Meetings accepted after preflight remain pending until the separate worker claims them.
The explicit Step 5 diagnostic command below performs indexing only. Unit/integration tests inject explicit provider
doubles; the browser test server uses `tests.browser_app:create_browser_app`
with an isolated SQLite database and test-owned preflight adapter. Production
has no environment flag that bypasses upload validation.

## Section-aware preparation (Step 4)

Preparation is available as the backend function
`ai_services.ingestion.preparation.prepare_meeting(store, session_id, meeting_id, config)`.
It loads the immutable original under its tenant/session scope and returns typed
`PreparedChunk` objects. It does not write SQLite records, change pending status,
call OpenAI, or write to Milvus. Worker/LangGraph integration follows in later steps.

Install local assets explicitly from `ai-services/`:

```bash
.venv/bin/python -m pip install -r requirements.txt
PYTHONPATH=src .venv/bin/python scripts/prepare_tokenizer.py
```

The requirements pin spaCy's English `en_core_web_sm` 3.8.0 package. The setup
script downloads the checksum-pinned public cl100k_base vocabulary into ignored
`.cache/tokenizers/`. Preparation itself performs no asset downloads. Missing or
corrupt assets fail with a setup error. `TOKENIZER_PATH` can select another local
copy of the same verified vocabulary; `PRESIDIO_LANGUAGE_MODEL` selects a local
English spaCy package and `PII_POLICY=mask` is required (also the default).

TXT and extracted DOCX text may include Markdown headings such as
`## Launch readiness` or `## Action items`. These are section boundaries, not
speaker turns. Explicit turn-leading `Next topic: Rollout.` and
`Moving on to: Actions.` transitions also create sections in all supported formats.
Ordinary mentions of topics do not. Without markers the transcript is one section.
Separate sections are never merged, even if short, and repeated heading titles
have separate IDs based on source position. DOCX uses extracted paragraph-line
positions; VTT/VDT uses original cue-line positions and retains milliseconds in
`originalTimestamp`. Existing turn IDs and normalized display timestamps remain.

Within sections, chunks target 300 tokens with a hard maximum of 450 including
all labels and overlap, and also respect the collection's 16384-byte text field.
Oversized turns split on sentences, then Unicode-safe token-aware spans. Overlap
is the previous complete turn (or its final complete sentence), capped at 60 tokens
including its citation label. It never crosses section boundaries or creates a
chunk without new source content. Chunk IDs are SHA-256 of meeting identity,
`section-v1`, and zero-based index. Algorithm changes require a new version.

Presidio masks detected PERSON, email, phone, IP, credit-card, IBAN and US SSN
entities locally. Speaker labels become deterministic meeting-local aliases.
Section titles and source filenames are also protected before becoming searchable
metadata. Email detection uses local patterns without public-suffix network
lookups. Detection is model/pattern based and is not a guarantee of finding every
identifier; additional entity policies can be added explicitly. Original source
files and evidence previews remain unchanged in local application storage.

Chunk metadata includes `embedding_model=text-embedding-3-small` (validated against
the actual Step 5 response), protected section title, boundary type/position, section
ID, source line range and per-fragment turn IDs/original timestamps. Fragment
text offsets refer to the **protected turn text**, while source lines and turn
IDs refer to the original transcript. No speaker name, raw utterance or raw
heading is added to external metadata. Preparation returns protected text;
it does not log transcript contents.

To exercise Step 4 against a synthetic attachment, call `prepare_meeting` using
its session and meeting IDs after a normal upload. Legacy extraction-only
attachments require re-upload because their original source is unavailable.
The focused offline checks can also be run directly:

```bash
.venv/bin/python -m pytest -q tests/unit/test_section_chunking.py tests/unit/test_preparation_privacy.py tests/integration/test_transcript_preparation.py
```

## Embeddings and Zilliz writes (Step 5)

`ingestion/indexing.py` coordinates `OpenAIEmbedder` and `TranscriptChunkStore`.
It validates the approved model, 1536 dimensions, existing collection schema,
immutable chunk IDs, one meeting scope and prepared text budgets before sending
any text. Only protected Step 4 text goes to OpenAI, unchanged. The response must
contain exactly one indexed vector per input; response order is mapped by input
index. Model mismatches, wrong dimensions, duplicate/missing indices, nonfinite
values and zero vectors fail explicitly. No chat-model call is involved.

Required settings are the existing backend `OPENAI_API_KEY`,
`OPENAI_EMBEDDING_MODEL=text-embedding-3-small`, `MILVUS_URI`, `MILVUS_TOKEN`,
`MILVUS_DB_NAME`, and `MILVUS_COLLECTION_NAME=meeting_transcript_chunks`.
`MILVUS_EMBEDDING_DIMENSION` must be 1536 when set. Local preparation assets
from Step 4 are also required. Optional bounded settings are:

```dotenv
EMBEDDING_BATCH_SIZE=32
OPENAI_EMBEDDING_TIMEOUT=30
MILVUS_VERIFY_ATTEMPTS=5
MILVUS_VERIFY_INTERVAL=0.5
```

Batches allow 1–64 chunks. Embedding request timeouts allow >0–120 seconds;
SDK automatic embedding retries are disabled. Verification allows 1–10 visibility
attempts with a 0–5 second delay; each Milvus request uses `MILVUS_TIMEOUT`.
These values are validated without echoing raw configuration. Clients and vectors
stay outside persistent workflow state; vectors live only for their current batch.

For each chunk the upsert contains `chunk_id`, `tenantid`, `sessionid`,
`meeting_id`, `chunk_index`, `chunk_text`, `dense_vector`, and `meta_data`.
`sparse_vector` is omitted because the existing collection's BM25 function
generates it from the same text used for embeddings. Stored metadata retains
source references and embedding model, but omits duplicated fragment text.
No collections or indexes are created, dropped or changed.

After writes, bounded Strong-consistency queries read **every expected chunk ID**
under the exact tenant/session/meeting scope. Verification compares the actual
IDs, scope, indices, text and compact metadata; a write acknowledgment or matching
count is insufficient. Missing rows get bounded visibility retries. Wrong records
or provider failures return safe errors. Re-running the same immutable attachment
upserts the same IDs and recovers partial writes without creating duplicate chunks.

To test a previously uploaded synthetic meeting from `ai-services/`:

```bash
PYTHONPATH=src MILVUS_CHECK_ON_STARTUP=false .venv/bin/python -m flask --app ai_services.app:create_app index-transcript --session-id SESSION_UUID --meeting-id MEETING_UUID
```

This explicit command makes billable OpenAI embedding requests and writes to the
configured existing Zilliz collection. It prints only verified IDs/model and
`sqlite_status_changed=false`, never transcript text, vectors or credentials.
Find the IDs in the upload response (`id` for the chat/session and `files[].id`
for the meeting), or inspect SQLite:

```sql
SELECT meeting_id, sessionid, tenantid, meeting_name, ingestion_status
FROM meeting WHERE is_active_data=TRUE ORDER BY created_date DESC;
```

In Zilliz's collection query viewer, filter by
`meeting_id == "MEETING_UUID" and sessionid == "SESSION_UUID" and tenantid == "TENANT_UUID"`.
Check `chunk_id`, `chunk_index`, `chunk_text`, and `meta_data.embedding_model`.

The diagnostic `index-transcript` command does **not** change SQLite status or
start a worker. Use the Step 6 worker below for the normal upload-to-ready flow.
The diagnostic command takes the same process lock to avoid running alongside
an active worker. On diagnostic failure, rerun with the same IDs.
Activity is checked through short scoped SQLite reads before/between network
operations and after verification; deletion aborts completion and is never undone.
Rows already written before deletion may remain in Zilliz; availability must still
be gated by active SQLite records in the later retrieval implementation.

Automated unit/integration tests use provider doubles, including API upload →
source preparation → embedding/upsert/readback and explicit CLI coverage. They
exercise partial writes, embedding failures, delayed/mismatched readback,
tenant/session isolation and deletion in flight without cloud/model calls. Live
smoke tests require development credentials and a designated test collection;
they are not run automatically against existing user data.

## Automatic ingestion and status (Step 6)

Run the combined backend from `ai-services/` using the existing virtual environment:

```bash
# Backend terminal: HTTP API + one ingestion worker.
.venv/bin/python scripts/run_backend.py
```

```bash
# Frontend terminal, from FE/: React, using its configured /api proxy target.
npm run dev
```

The supervisor uses the same Python interpreter, backend working directory and
`.env` for both children. It starts the API first so SQLite initialization finishes
before the worker opens the database. It announces `backend.ready` only after the
API is listening and the worker has initialized dependencies, taken its process
lock and recovered interrupted jobs. The worker skips duplicate startup cloud
checks, while each indexing job still validates the existing collection.

Ctrl+C or SIGTERM stops the pair. The worker can finish its current job within the
configured shutdown grace; a second interrupt or expired grace terminates remaining
owned children. Interrupted indexing is recovered at the next worker start. If
either child exits unexpectedly, the supervisor reports which service/code failed,
stops its companion and exits nonzero. It does not silently restart failed children.
Existing port listeners or an existing worker are refused before launch and left
untouched. Flask's debug reloader is disabled; restart this one command after
backend code changes so the API and worker use the same version.

Optional launcher settings in `ai-services/.env`:

```dotenv
FLASK_RUN_HOST=127.0.0.1
FLASK_RUN_PORT=5000
BACKEND_STARTUP_TIMEOUT=60
BACKEND_SHUTDOWN_TIMEOUT=60
```

Equivalent overrides are `--host`, `--port`, `--startup-timeout`, and
`--shutdown-timeout`. Timeouts must be greater than zero and at most 300 seconds.
Changing the API port also requires adjusting the frontend `API_PROXY_TARGET`.
Use a file-backed SQLite database; separate API/worker processes cannot share an
in-memory SQLite connection. No new dependencies are required for this launcher.

For maintenance, the original commands remain available separately:

```bash
PYTHONPATH=src .venv/bin/python -m flask --app ai_services.app:create_app run --host 127.0.0.1 --port 5000
PYTHONPATH=src MILVUS_CHECK_ON_STARTUP=false .venv/bin/python -m flask --app ai_services.app:create_app ingestion-worker
```

The standalone Flask command starts only the API. Worker startup belongs to the
supervisor/explicit worker command and never to `create_app` or the reloader.

`ingestion-worker --once` recovers interrupted work, processes at most one pending
meeting and exits. `--poll-interval 1` controls the idle poll delay (0.1–10 seconds).
The continuous worker waits when idle and only attempts pending jobs. Failed jobs
require explicit retry, preventing unbounded provider calls. SIGTERM finishes the
current bounded operation/job and releases ownership; abrupt termination is
recovered on the next start. A once-mode job failure exits nonzero.

The worker holds a per-database/tenant OS advisory lock under the managed
artifact directory. A second worker, or the manual indexing diagnostic, cannot
take ownership or requeue another process's running jobs. This is a local,
single-worker design using a shared filesystem; it does not implement distributed
leases. Never launch workers from Flask startup hooks or reloader processes.

SQLite remains the durable source of status. Under short write transactions the
worker conditionally claims `pending → indexing`, and commits `ready` only after
exact Zilliz verification. Terminal failures commit `failed`. All status changes
update `updated_by` and `updated_date`. After restart, active interrupted indexing
jobs become pending and replay the same immutable original and chunk IDs.
Deleted meetings are excluded from recovery and cannot become ready via late
completion. No placeholder conversation exchange is inserted.

`workflows/ingestion.py` compiles one typed graph per worker process:
`START → load_and_parse → prepare_chunks → embed_and_upsert → verify → END`.
Only IDs, counts and a verification flag appear in graph state. Clients, local
source text and prepared chunks live in ephemeral runtime context; raw embedding
arrays remain batch-local. There is no graph checkpointer and implicit external
LangSmith tracing is disabled for ingestion. SQLite provides job durability.

The checked-in SQL and Milvus schemas remain unchanged. Sanitized failure
details live at `<database-stem>.files/ingestion/<tenant>/<meeting-hash>.json`.
They are published before the failed SQL commit and are shown only when their
timestamp matches that committed status. Missing/stale details produce a generic
safe failure message. Back up the whole artifact directory with SQLite; no raw
transcript text or credentials are written into failure messages/logs.

New scoped endpoints, under the existing conversation API:

- `GET /api/conversations/<session_id>/files/status`: small active attachment
  records with `ingestionStatus`, `ingestionUpdatedAt`, `ingestionError` and
  `searchStatus`; no transcript bodies. This still works if a source is missing.
- `POST /api/conversations/<session_id>/files/<meeting_id>/retry`: failed → pending,
  returning HTTP 202. It retains the meeting, source, upload request and chunk IDs.
  Another tenant/session or deleted meeting returns 404; a job already queued or
  ready, or an unavailable original, returns 409. Upload HTTP retries continue
  to return the existing status and do not themselves requeue a failed meeting.

React displays Pending, Indexing, Ready (transcript indexed), or the failed job's
message and a Retry indexing button per attachment. It polls active work every
1.5 seconds and status-service outages every 4 seconds. Terminal states stop idle
polling; opening/restoring a thread or using Refresh indexing status reads fresh
state. Requests and late responses stay scoped to their original conversation.
Status updates preserve draft, selection, evidence coordinates and conversation
scroll. Q&A remains explicitly unavailable; indexed does not mean answers exist.

Normal verification: upload synthetic text from React, observe its pending then
ready file card, inspect its `meeting_id` in SQLite using the query above, and use
the same tenant/session/meeting filter in Zilliz. A ready state is committed only
after all expected chunk IDs pass scoped content/metadata readback.

Automated tests cover normal API upload → actual SQLite/LangGraph worker →
provider doubles → ready UI, failure/retry, partial-write crash/restart, concurrent
claiming, duplicate-worker rejection, scope isolation, deletion during processing,
status-service outages and mobile evidence/return flows. The browser-only factory
`tests.browser_app:create_browser_app` launches a test-owned worker with synthetic
embedding/Zilliz/PII adapters. Production `ai_services.app:create_app` has no such
bypass or automatic worker. The View as identities remain a UI simulation;
production authorization belongs to the backend. Live cloud tests require actual
credentials and a designated test collection and are reported separately.

## SQLite connection check

SQLite uses the backend `.env`: `DATABASE_URL` selects the database and
`SQLITE_TIMEOUT=10` sets the connection/busy-lock wait in seconds (greater than
0, up to 60). A blank URL retains the existing `instance/conversations.sqlite3`
default. To pin the current database, use an absolute URL such as
`DATABASE_URL=sqlite:////absolute/path/to/ai-services/instance/conversations.sqlite3`.
Restart Flask after changing either setting. Foreign-key enforcement remains enabled.

Startup logs `SQLite startup check: CHECKING` followed by `CONNECTED` after
probing the configured connection and read access to `meeting` and `conversation`.
This local check also runs when Milvus startup checks are disabled. If required
SQLite initialization or the probe fails, startup logs `UNAVAILABLE` and stops;
existing schema-mismatch diagnostics remain available and no automatic migration
or reset is attempted.

From `ai-services/`, check the configured database without starting an HTTP server:

```bash
PYTHONPATH=src MILVUS_CHECK_ON_STARTUP=false .venv/bin/python -m flask --app ai_services.app:create_app check-sqlite
```

The probe uses `SELECT 1` and zero-row table queries through the application's
existing connection pool, then releases its connection. It does not read transcript
or chat content, write records, or test write permissions. The Flask factory still
performs its normal initialization: an empty configured database is initialized
with the canonical schema before the command runs. Connection failures produce a
nonzero exit and sanitized diagnostics.

## Logging

API responses include a server-generated `X-Request-ID`; storage error responses
also include `error.request_id` and a safe `error.reason_code`. Search console
logs for that ID, then use `meeting_id` to follow the attachment into worker logs.
No incoming request ID is trusted as a log label.

Ingestion events report batch receipt, file format/bytes, parsing turn/speaker/line
counts, staging, preflight, committed upload IDs/status, graph stages and durations,
chunk/token counts, embedding batch/model/dimension, upsert and exact verification
counts. Filenames, speaker names, transcript text, questions, vectors, credentials,
SQL statements/parameters and traceback locals are excluded. Source keys contain
only server-generated scope/record hashes. Colors remain enabled by default.

Storage failures now identify the operation and phase (`connect`,
`begin_immediate`, `execute`, `commit`), elapsed time, configured timeout,
native SQLite error code/name, a fixed safe cause, corrective action, and source
function/line locations. Raw SQLAlchemy exception strings are never printed,
because they can contain SQL values. For example, a held write transaction reports:

```text
sqlite.transaction_failed operation=create_conversation phase=begin_immediate
error_code=sqlite_busy sqlite_name=SQLITE_BUSY
reason=SQLite database is locked by another transaction
action=Commit or roll back pending edits in DB Browser for SQLite or other writers, then retry.
```

An `OperationalError` alone does not establish the cause. `SQLITE_BUSY`/`LOCKED`
means another transaction is blocking access; finish DB Browser edits or another
writer and retry with the original upload request IDs. `sqlite_cantopen` means
path/access trouble, `sqlite_readonly` means write-permission trouble, and
`sqlite_schema_mismatch` means the configured database lacks a required object.
No timeout or journal-mode changes are applied automatically by diagnostics.

The service uses the installed Rich console handler with `colors=True` by default.
Startup, completed requests (method, route template, status, duration), successful
upload file/byte counts, and storage failures are logged to stderr. Request bodies,
transcript text, filenames, query strings, and credentials are excluded from these
application logs. Werkzeug retains its own development-server access logs.

### Q&A events

Every service log line emitted while answering a question carries `session_id` and
`exchange_id`, appended automatically (plus `request_id`), so one grep follows a
question through retrieval, model calls, review and storage. Q&A events:

| Event | Meaning |
|---|---|
| `qa.request_started` / `qa.request_complete` | Start, and a summary with `status`, `duration_ms`, `model_calls` and the `input_tokens`, `output_tokens`, `cached_tokens` totals (the review call is included). |
| `qa.llm_usage` | One line per model call: `node` (`draft` or `review`), `model`, token counts and `latency_ms`. Tokens read `-` when the provider reports none. |
| `retrieval.search_complete` | `chunks`, candidate `pool`, and `embed_ms`, `milvus_ms`, `duration_ms`. |
| `qa.tool_complete`, `qa.draft_complete`, `qa.review_complete` | Stage completion with `duration_ms`. |
| `qa.answer_rejected reason=<code>` | A guard refused model output. The code and counts say which one (table below). |
| `qa.request_failed ... reason=<code>` | The final failure line repeats the same `reason`, with duration and token totals. |
| `qa.prompt_rule applied=person_placeholder` | The question contained a masked `<PERSON>`, so the placeholder rule was added to the prompt. |
| `qa.draft_normalized` | A known misplaced field (`missing_detail` at the top level) was moved onto its claims. |
| `qa.citations_repaired` | A citation's IDs were wrong but its quote appeared in exactly one retrieved turn, so it was pointed there (`chunk_ids_fixed`, `turn_ids_fixed`). The quote must still match verbatim. |
| `qa.partial_answer verified=N omitted=M reasons=...` | Some claims failed verification and were left out; the rest were returned. `omitted` is also in the answer JSON so the UI can say so. |
| `qa.auto_retry reason=... next_attempt=N` | A verification check rejected the answer for a reason a second attempt often fixes, so the whole question was run again (see `QA_AUTO_RETRIES`). |
| `qa.guardrail stage=input\|output mode=... decision=allow\|block\|would_block\|error rail=... reason=...` | One guardrail check. Codes and timings only; never question or answer text. See `docs/guardrails.md`. |
| `qa.request_declined stage=... rail=... reason=...` | Enforcement declined the request. This is a stored answer with status `declined`, not a failure, and it is never retried. |
| `qa.request_replayed` | An idempotent retry returned the stored answer without model calls. |

The model is shown short references (`C3` for a chunk, `C3.T2` for a turn) instead of 64-character
chunk IDs and long turn IDs, because models mis-copy long identifiers, especially across several
meetings. References are translated back to real IDs server-side; storage, validation and the UI
only ever see real IDs.

Each claim is verified independently. A claim that fails a local check or is judged unsupported by the
independent reviewer is left out and counted in `omitted`; nothing unverified is ever returned. The
request fails only when evidence claims were submitted and none survived, or when the reviewer returns
unusable output. Failures caused by the model's own output (verification, structure, citation and
wording checks) are retried automatically up to `QA_AUTO_RETRIES` times (default 1); budget, provider,
search, configuration and unavailable-evidence failures are not retried. `qa.request_complete` and
`qa.request_failed` report `attempts` and token totals summed across attempts.

Rejection `reason` codes: `invalid_tool_response`, `inconsistent_tool_call_ids`,
`unavailable_tool`, `tool_call_limit`, `model_call_limit`, `context_budget_exceeded`,
`invalid_structured_output` (with `fields=location:type`, never values),
`citation_not_in_retrieved_evidence`, `no_supported_observation`, `chunk_not_retrieved`,
`turn_not_in_chunk`, `passage_unresolved`, `quote_not_verbatim` (`matches_after_normalizing=True`
means only whitespace, case or punctuation differs; `False` means a paraphrase),
`cited_meeting_unavailable`, `cited_turn_unavailable`, `absence_claim_from_partial_search`,
`ambiguous_speaker_alias`, `speaker_marker_not_cited`, and for the independent reviewer
`review_provider_error`, `review_malformed_response`, `review_schema_violation`,
`review_index_mismatch`, `review_claim_unsupported` (with `unsupported_claims=[indices]`).
Retrieval adds `retrieval.invalid_evidence reason=...`, and failures tagged
`milvus_search_failed`, `milvus_context_failed` or `embedding_provider_<code>`.

These lines contain identifiers, field names, types, counts and timings only. Claim
text, quotes, passages, questions and model output are never logged, and the names of
unexpected model-chosen fields are replaced with `<unexpected-field>`. Cost in dollars is
deliberately not computed because provider prices change; derive it from the token counts.

Set `LOG_LEVEL=DEBUG` (or another standard Python log level) in the backend `.env`
to change verbosity. Set `LOG_COLORS=false` for plain console output when collecting
logs. Restart Flask after changing these settings. Repeated app initialization
replaces the service handler rather than adding duplicate handlers.

## Planned next: Step 7 Q&A agent

Step 7 remains a tool-calling meeting Q&A agent using ChatOpenAI and read-only
evidence tools: list selected meetings, hybrid-search transcripts, get exact
evidence/context, and scan bounded meeting sections when needed. Tools enforce
backend tenant/session/selected-meeting scope and active/ready status. Answers
require validated stable-turn citations, bounded tool/model calls and explicit
insufficient-evidence handling. Ingestion keeps its deterministic LangGraph
workflow. Build/review evidence tools first, then agent and chat integration.
Step 7 implementation remains pending; the launcher does not add Q&A agent code.

## Verification

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check src scripts tests
.venv/bin/python -m pip check
```

Tests use temporary SQLite databases and block socket connections. They verify
the CRUD lifecycle, persistence across app instances, message/tenant isolation,
soft deletion, input limits, pagination, recoverable storage errors, UTF-8 extraction,
atomic upload batches, stable turn IDs, conversation-scoped file reads, and
cumulative limits (including concurrent uploads), Teams DOCX paragraphs, VTT voice
labels, VDT aliases, invalid documents/cues, preview isolation, and Word expansion limits.
Milvus tests cover lazy/concurrent client reuse, configuration validation, secret
redaction in application errors, timeouts, failure recovery, cleanup, CLI status,
and independence from SQLite routes using a mocked SDK. Startup tests also
verify connected, unavailable, and unconfigured logs and the opt-out behavior.
Canonical storage tests verify zero placeholder exchanges, exact tables and
constraints, missing-artifact errors, transaction cleanup, and legacy migration
with backup, rollback, and unknown-layout rejection. Browser tests use temporary
SQLite storage and explicitly disable cloud startup checks.
Durable-upload checks cover exact BOM/CRLF bytes, restart replay, concurrent
duplicate creation, replays at full file/byte limits, immutable metadata/content,
scoped IDs, optional dates, and current status preservation. Browser checks also
simulate a committed upload with a lost HTTP response and recover the same IDs
after refresh without creating duplicate attachments or chat exchanges.
