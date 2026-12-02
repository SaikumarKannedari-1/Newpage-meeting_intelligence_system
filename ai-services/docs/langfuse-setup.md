# Langfuse Q&A and ingestion tracing

This checkpoint sets up the existing pinned `langfuse==5.3.0` SDK for Flask and the
separate ingestion worker. It authenticates the optional backend connection and
manages process cleanup. Both Q&A and transcript ingestion export metadata-only traces.

## Configuration

Copy the example fields into the backend `.env`, keeping keys outside source control:

```dotenv
LANGFUSE_ENABLED=true
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_BASE_URL=
LANGFUSE_TRACING_ENVIRONMENT=development
LANGFUSE_TIMEOUT=3
LANGFUSE_SHUTDOWN_TIMEOUT=2
```

Fill in your project's keys and the base URL for its Cloud region or self-hosted
installation. HTTP and HTTPS base URLs are accepted, including a reverse-proxy
path prefix; embedded credentials, query parameters and fragments are rejected.
SDK 5.3 requires Langfuse Cloud or a compatible self-hosted v4 server (at least
4.59.0). See the [SDK compatibility documentation](https://langfuse.com/docs/observability/sdk/overview).

Disabled is the default. When disabled, unused connection values are ignored and
no SDK client, telemetry thread, authentication request or exporter is constructed.
Native `LANGFUSE_TRACING_ENABLED=false` and `OTEL_SDK_DISABLED=true` opt-outs are
also respected. An enabled connection requires both keys and an explicit base URL.
Timeouts accept finite numbers from 0.1 to 10 seconds.

Restart both backend processes after changing settings:

```bash
# From ai-services/
.venv/bin/python scripts/run_backend.py
```

Read-only connectivity check:

```bash
PYTHONPATH=src .venv/bin/python -m flask --app ai_services.app:create_app check-langfuse
```

The command returns nonzero for unavailable telemetry. Disabled telemetry is
reported as disabled, with no network call. The Flask factory also performs its
usual SQLite/Milvus checks; this command never calls an LLM or creates a trace.

## Startup and failure behavior

`app.extensions["langfuse"]` owns the process connection. One enabled connection is
reused across repeated Flask factories in that process. Changed settings require a
restart; an active client is not silently replaced. The existing launcher uses
separate API/worker processes, so each owns its own SDK client. Initialize after
worker process creation in any future WSGI deployment; preloaded/forked hosting is
outside this local-launcher checkpoint.

Logs report one of:

- `Langfuse startup check: CHECKING` before an enabled connection is authenticated
- `Langfuse startup check: DISABLED`
- `Langfuse startup check: CONNECTED capture=metadata_only pipelines=qa,ingestion`
- `Langfuse startup check: UNAVAILABLE` with safe setting names or error type/status

Authentication checks use the SDK's read-only project endpoint with a per-request
timeout and retries disabled. This confirms project-key authentication, not trace
ingestion, dashboard visibility or export permissions. Network timeout is a
transport-operation bound, not a hard process deadline for DNS or SDK initialization.
Configuration errors, rejected keys, empty project responses and connection/SDK
errors leave Flask and ingestion available. There is no automatic retry loop.

The connection only exposes a client after a successful check; otherwise
`get_client()` returns `None`. No credential, project response or raw SDK exception
is logged. SDK diagnostics are suppressed because they can include keys or response
bodies; the application's colored, correlated logs remain available.

## Capture and shutdown

The SDK uses an isolated OpenTelemetry provider. Only explicitly named application
observations marked as managed are exported. One `meeting.question` root contains
agent drafting, retrieval search/context, query embeddings, answer validation, model review and exchange
persistence spans. Replayed exchanges get a new root with `replayed=true` and no model
calls. Failed stages carry an error level and an allowlisted `error_reason` in metadata
and `statusMessage`, without exception strings or stack traces. Unknown reasons become
`unclassified_error`. The Q&A root also records the safe API `error_code`.

Exported metadata is limited to canonical tenant/session/exchange/request UUIDs,
counts, answered/insufficient-evidence status and fixed boolean flags. Langfuse sessions
group questions by `tenant_id:session_id`. Generation observations contain the configured model
name and provider-reported input/output tokens when supplied. Durations come from span
timestamps. No token counts or costs are invented when the provider omits usage.
Application logs include the trace ID alongside existing request/session/exchange IDs.
Search the root metadata by those IDs to correlate with SQLite and service logs.

The final exporter reconstructs spans with allowlisted attributes and a static resource
and instrumentation scope. It strips input/output, prompts, tool arguments/results,
transcript passages, vectors, arbitrary metadata, events, links and status descriptions.
Only known rejection codes are allowed in the separate Langfuse status-message attribute.
SDK public keys are removed from scope attributes; credentials exist only in transport
authentication headers. There is no raw-content capture switch. No LangChain callback
handler or automatic Flask instrumentation is attached; LangSmith tracing remains disabled.

### Ingestion pipeline

Every claimed meeting creates an `ingestion.meeting` root. Its children are:

1. `ingestion.load_and_parse`: source loading and parsing, with turn count.
2. `ingestion.prepare_chunks`: PII masking and section-aware chunking, with chunk/token counts.
3. `ingestion.embed_and_upsert`: bounded batches containing `ingestion.embed` and
   `ingestion.upsert` spans, with batch index and chunk count. The real OpenAI adapter
   creates `ingestion.embedding` observations with model and reported token usage.
4. `ingestion.verify`: exact scoped Milvus readback.
5. `ingestion.persist`: guarded SQLite status completion.

Root metadata includes `tenant_id`, `session_id`, `meeting_id`, a fresh `job_attempt_id`,
and final `ingestion_status` (`ready`, `failed` or `cancelled`). Failures carry an
allowlisted `error_code` and `failed_stage`; exception messages remain excluded.
Cancelled/deleted jobs never appear as ready. A retry or recovered interrupted job gets
a new trace/attempt ID and retains its immutable meeting ID and deterministic chunk IDs.
Idle worker polling produces no trace. Claims and recovery remain ordinary SQLite
operations; trace creation starts only after a job has been claimed.

The worker gets its process-owned connection from the existing Flask CLI registration.
LangGraph automatic callbacks and LangSmith tracing remain disabled. Graph state remains
IDs/counts only. Explicit observations carry context across graph execution without
serializing runtime clients, source text or vectors. Logs share the trace, meeting,
session, tenant and attempt IDs. Filenames and managed source paths are not exported.

The diagnostic `index-transcript` command is traced too. It sets `manual=true` and a
successful outcome of `verified`, while preserving its existing behavior of leaving
SQLite ingestion status unchanged. Production upload ingestion still runs through the
worker and marks ready only after verified writes and the guarded SQLite commit.

To try it, enable the existing Langfuse settings above and restart from `ai-services/`:

```bash
.venv/bin/python scripts/run_backend.py
```

Upload a synthetic transcript through React, then find `ingestion.meeting` in Langfuse
and filter its metadata by the attachment's `meeting_id`. Its session is grouped with
Q&A under `tenant_id:session_id`. The live dashboard/export check remains a manual step;
automated tests use in-memory exporters, not your cloud project.

An SDK shutdown helper daemon starts during initialization, before interpreter
shutdown. Normal Python exit requests SDK shutdown, which includes flushing; CLI
ingestion/indexing commands also explicitly close the connection. The caller waits
at most `LANGFUSE_SHUTDOWN_TIMEOUT`. Slow SDK flush logs a timeout and may lose
pending telemetry rather than block application exit. This relies on the pinned
SDK unregistering its native exit callback before flush; a subprocess test checks
that ordering with a deliberately stuck SDK flush. SDK upgrades must rerun it.

The local launcher sends SIGINT to Flask so Werkzeug exits normally and runs cleanup;
the worker keeps its existing graceful SIGTERM handler. No threads are created inside
an `atexit` handler. Abrupt termination, SIGKILL and
an unhandled OS termination signal cannot guarantee a flush. Future production
hosting should call `app.extensions["langfuse"].close()` from its graceful worker
shutdown hook. Cleanup is idempotent and is not performed after each HTTP request.

## Verification and changed files

Offline checks:

```bash
.venv/bin/python -m pytest -q tests/unit/test_langfuse.py tests/unit/test_qa_tracing.py tests/integration/test_langfuse_setup.py tests/integration/test_qa_telemetry.py
.venv/bin/python -m pytest -q tests/integration/test_ingestion_telemetry.py
.venv/bin/python -m pytest -q
.venv/bin/ruff check src tests scripts
.venv/bin/ruff format --check src tests scripts
.venv/bin/python -m pip check
```

Tests cover configuration, disabled/no-network mode, secret-safe failures, once-only
client creation, nonfatal Flask startup, actual SDK authentication through mock HTTP,
provider isolation, bounded shutdown and subprocess exit. Real SDK in-memory exports
verify span hierarchy, token usage, complete-envelope privacy, concurrent request isolation,
nonfatal exporter failures and the actual Flask Q&A/replay/error paths. Generic backend and browser
tests explicitly disable developer-configured telemetry. No live Langfuse check or
synthetic trace has been sent by these tests.

When `answer.validation` is marked ERROR, first inspect `error_reason` on that span
and `error_code` on `meeting.question`. For example, `quote_not_verbatim` explains a
rejected quote, while `answer_not_verified` identifies the API result. This is an
application validation failure, not evidence of a Langfuse connection/export failure.
Older traces contain only `failed=true`; their exact rejection reason must be found
in the corresponding `qa.answer_rejected` or `qa.request_failed` service log using
the trace's request/exchange ID. Restart the backend to enable the richer diagnostics
for new attempts. Historical exports cannot be reconstructed from their flags alone.
A rejected automatic attempt can remain visible as an ERROR child even when a later
attempt succeeds. Inspect the root's final level and `answer_status` to distinguish
that recovered question from a terminal request failure.

Application Q&A and ingestion roots are exported without the SDK's synthetic remote
parent. Children retain their real parent IDs, avoiding missing-parent references in
the dashboard while preserving the shared trace ID.

Ingestion checks use normal Flask uploads, real SQLite status updates, the compiled
LangGraph, real SDK in-memory exports and synthetic external providers. They cover
stage/batch parentage, embedding usage, partial writes and retries, deletion races,
invalid sources, interrupted-job recovery, idle polling, disabled/unavailable telemetry,
export transport failure, manual indexing and worker CLI injection/flush.

Q&A implementation adds `observability/qa_tracing.py` and hooks into `qa_service.py`,
`qa_agent.py`, `answer_validation.py`, `retrieval/evidence.py`, `storage/qa_exchanges.py`,
`observability/langfuse.py`, `ingestion/embeddings.py`, `app.py`, and
`devserver.py`. Updated tests include `test_langfuse.py` and `test_backend_supervisor.py`;
configuration comments in `.env.example` also reflect the new capture boundary. Test additions are
`tests/unit/test_qa_tracing.py` and `tests/integration/test_qa_telemetry.py`.
Ingestion tracing extends the shared privacy policy in `observability/qa_tracing.py`
and updates `ingestion/worker.py`, `ingestion/commands.py`, `ingestion/indexing.py`,
`ingestion/preparation.py`, `workflows/ingestion.py`, `observability/langfuse.py`,
`.env.example`, `tests/unit/test_langfuse.py` and this note. It adds
`tests/integration/test_ingestion_telemetry.py`.
The frontend, existing databases/collections and submission README are unaffected.
