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

The frontend starts empty and creates a conversation on its first confirmed
upload or submitted question, then appends user messages and transcript files.
New conversation and View as changes start a separate server thread on the next
send or upload. Selections and identity claims are not sent to the API. The
frontend stores its history, drafts, and attachments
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

## Zilliz Cloud / Milvus connection

The existing pinned `pymilvus` dependency provides the Zilliz client. Add these
backend-only settings to `ai-services/.env` using `.env.example` as a template:

```dotenv
MILVUS_URI=https://YOUR_CLUSTER_ENDPOINT
MILVUS_TOKEN=
MILVUS_DB_NAME=default
MILVUS_COLLECTION_NAME=meeting_transcript_chunks
MILVUS_EMBEDDING_DIMENSION=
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

Normal service startup now performs one authenticated, read-only connection
check and logs `Milvus startup check: CONNECTED` with a collection count on
success. An empty cluster is healthy. Missing URI/token logs `NOT CONFIGURED`;
connection or read-access failure logs `UNAVAILABLE`. Flask startup continues
after these failures so existing conversation/upload routes remain usable.
The check runs during app initialization, before the server accepts requests,
and uses the configured SDK timeouts. A successful client is retained for reuse.

Set `MILVUS_CHECK_ON_STARTUP=false` to skip the automatic check (for example,
when running CLI-only commands). Automated tests skip it regardless of this
setting, unless directly exercising the startup behavior with a mock SDK.
Existing conversation and upload requests do not perform their own cloud checks.
Leaving both URI and token blank allows SQLite-only development. Invalid
settings are still rejected at startup with a sanitized field error. Restart
Flask after changing settings. There is no public connection-check HTTP endpoint.

### Collection initialization

After a successful startup connection check, the service checks
`MILVUS_COLLECTION_NAME` (default `meeting_transcript_chunks`) in `MILVUS_DB_NAME`.
An explicitly configured collection name continues to take precedence.
It uses the SDK's [has_collection](https://docs.zilliz.com/reference/python/python/Collections-has_collection)
before attempting [create_collection](https://docs.zilliz.com/reference/python/python/Collections-create_collection).

- `EXISTS`: leave the collection unchanged and skip creation.
- `DEFERRED`: the collection is missing, but `MILVUS_EMBEDDING_DIMENSION` is unset;
  log the required setting and skip creation rather than guessing a vector size.
- `CREATING` / `CREATED`: create a missing collection with the supplied schema.
- `UNAVAILABLE`: a check or creation failed; log a sanitized error and continue
  API startup. A later startup can retry.

`config/milvus_schema.py` builds the supplied schema with `auto_id=False` and
`enable_dynamic_field=False`:

| Field | Type / configuration |
| --- | --- |
| `chunk_id` | VARCHAR(64), primary key |
| `tenantid`, `sessionid`, `meeting_id` | VARCHAR(36) each |
| `chunk_index` | INT32 |
| `chunk_text` | VARCHAR(16384), analyzer enabled |
| `dense_vector` | FLOAT_VECTOR, dimension from `MILVUS_EMBEDDING_DIMENSION` |
| `sparse_vector` | SPARSE_FLOAT_VECTOR, generated by BM25 |
| `meta_data` | JSON |

The `transcript_bm25` function maps `chunk_text` to `sparse_vector`. The dense
index is `AUTOINDEX` with `COSINE`; the sparse index is `SPARSE_INVERTED_INDEX`
with `BM25`. Both indexes are passed with the schema to `create_collection`.

Set `MILVUS_EMBEDDING_DIMENSION` to the embedding model's actual positive integer
output dimension before restarting Flask. There is no default dimension and no
model API call to infer one. Missing dimension only defers creation when the
collection is absent. Existing collections remain unchanged. Collection creation
does not upload transcript text or calculate dense embeddings.

Creation is serialized within one app. If another worker creates the collection
between the existence check and creation, the service rechecks existence and
both required index definitions before accepting that result. A partial creation
with missing indexes is logged as a failure. Existing schemas and indexes are
not altered or recreated; existing collection compatibility is not automatically
migrated. Inspect and repair partial or incompatible pre-existing collections
explicitly instead of expecting startup to replace data.

The startup flag `MILVUS_CHECK_ON_STARTUP=false` disables both the automatic
connection check and collection initialization. The `check-milvus` CLI command
itself only checks connectivity; set this flag to false for a CLI-only check
without automatic startup initialization. Creation requires collection and index
creation permissions in addition to metadata-read permissions.

There are no embeddings, transcript indexing, retrieval, or LLM calls. Unit tests
mock the SDK and require neither credentials nor network access. A live cluster
check requires your actual endpoint and token.

## Logging

The service uses the installed Rich console handler with `colors=True` by default.
Startup, completed requests (method, route template, status, duration), successful
upload file/byte counts, and storage failures are logged to stderr. Request bodies,
transcript text, filenames, query strings, and credentials are excluded from these
application logs. Werkzeug retains its own development-server access logs.

Set `LOG_LEVEL=DEBUG` (or another standard Python log level) in the backend `.env`
to change verbosity. Set `LOG_COLORS=false` for plain console output when collecting
logs. Restart Flask after changing these settings. Repeated app initialization
replaces the service handler rather than adding duplicate handlers.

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
cumulative limits (including concurrent uploads), Teams DOCX paragraphs, VTT voice
labels, VDT aliases, invalid documents/cues, preview isolation, and Word expansion limits.
Milvus tests cover lazy/concurrent client reuse, configuration validation, secret
redaction in application errors, timeouts, failure recovery, cleanup, CLI status,
and independence from SQLite routes using a mocked SDK. Startup tests also
verify connected, unavailable, and unconfigured logs and the opt-out behavior.
