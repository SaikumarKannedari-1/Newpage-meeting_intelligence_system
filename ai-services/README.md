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

## Endpoints

All routes are defined in `src/ai_services/api/routes.py`. IDs are UUID strings;
timestamps are UTC ISO 8601 strings. This initial API is single-user, without
authentication or meeting scope.

The React frontend calls this API through Vite's `/api` proxy. Run this server on
port 5000 and run `npm run dev` in `FE/` in another terminal. No CORS configuration
is needed for this development flow because browser requests use the frontend origin.
`FE/.env.example` documents the optional `API_PROXY_TARGET` override.

The frontend creates a conversation on its first submitted question and appends
user messages. It shows persistence status separately from its synthetic demo
answers. New conversation and View as changes start a separate server thread on
the next send. The initial example, transcripts, selections, and demo answers are
not sent to the API. Historical server conversations are not restored in the UI yet.

| Method | Path | Request / behavior |
| --- | --- | --- |
| POST | `/api/conversations` | `{}` or `{"title":"Pilot review"}`; returns metadata, empty `messages`, and `Location`, status 201 |
| GET | `/api/conversations?limit=20&offset=0` | Newest-first metadata with `conversations`, `total`, `limit`, and `offset` |
| GET | `/api/conversations/{id}` | Metadata plus chronologically ordered `messages` |
| PATCH | `/api/conversations/{id}` | `{"title":"Launch decisions"}`; returns updated metadata |
| DELETE | `/api/conversations/{id}` | Deletes the conversation and its messages; empty response, status 204 |
| POST | `/api/conversations/{id}/messages` | `{"content":"What changed?"}`; saves one user message, status 201 |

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
deletes, input limits, pagination, and recoverable storage errors.
