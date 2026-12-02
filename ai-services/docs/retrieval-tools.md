# Step 7.2: meeting evidence tools

These tools now power the complete Q&A flow. See [the Step 7 handoff](step-7-handoff.md)
for the current integration; the sections below document the original tool checkpoint.

This review checkpoint provides backend tools only. Flask routes, React, conversation
persistence and ingestion are unchanged. No chat model or agent is constructed.

`retrieval/scope.py` checks the existing SQLite records. `retrieval/evidence.py`
uses the existing Milvus connection and OpenAI embedding adapter. `retrieval/tools.py`
exposes `search_meetings` and `expand_meeting_context` as LangChain StructuredTools.
There are no new dependencies, environment variables, schemas or migrations.

## Calling from a future request handler

```python
scope = MeetingScope(session_id, tuple(selected_meeting_ids))
evidence = MeetingEvidence(store, milvus_connection, app.config, scope)
try:
    tools = build_evidence_tools(evidence)
    result = tools[0].invoke({"query": question})
finally:
    evidence.close()
```

Create a fresh instance per question, using server-owned tenant context from the store
and validated session/selection IDs. Never reuse one across requests or identities.
The current hardcoded workspace tenant remains a local development convention;
production identity and authorization must be established by the backend.

## Search and evidence contracts

- Both tools require all selected meetings to be active, ready and in the same
  tenant/session. They recheck SQLite after remote operations, discarding results
  if the selection has become unavailable. Transactions end before network calls.
- Search accepts 1–2000 characters and returns 1–5 chunks per selected meeting
  (default 3; at most 10 meetings). Separate per-meeting searches preserve coverage
  across meetings. Dense COSINE and built-in BM25 results are fused using RRF.
  Each leg fetches a candidate pool of 60 per meeting (`CANDIDATE_POOL`); only the
  requested 1–5 chunks are returned, so the pool does not grow the model's context.
  Dense results count twice (`DENSE_WEIGHT = 2`) because BM25 cannot match spelling
  variants such as "roll out" and "rollout". Milvus's `RRFRanker` has no per-leg
  weights, so the dense request is repeated once per unit of weight. RRF's constant
  (`RRF_SMOOTHING = 60`) only damps rank differences and is unrelated to the pool size.
  The implementation follows the installed PyMilvus 3.0 API:
  <https://milvus.io/api-reference/pymilvus/v3.0.x/MilvusClient/Vector/hybrid_search.md>.
- Search sends a locally masked question to embeddings and BM25. Exact speaker
  names are first mapped to the per-meeting aliases used during ingestion.
  Original names and transcript previews stay local. No provider calls occur when
  creating the tools; invoking search uses OpenAI embeddings and Milvus reads.
- Results contain protected text, section, immutable meeting/revision/chunk IDs,
  and source turn IDs, line ranges, timestamps and speaker aliases. References
  are checked against local extraction artifacts, including repeated timestamps.
  The future UI adapter can map these coordinates to existing citation controls;
  it must resolve original speaker labels locally rather than send them to a model.
- Context accepts only an ID issued by the same instance. It reads neighboring
  chunk indices with radius 0–2, returns them in transcript order, and validates
  the target still exists. It never embeds or returns the original unmasked text.
- `coverage` describes returned results per meeting. `exhaustive: false` means
  that empty search results cannot establish that a decision or deadline was absent.
  Service failures raise a different error from successful empty retrieval.
- Tool arguments cannot override tenant, session or selected meeting IDs. Provider
  failures are sanitized; logs contain IDs/counts/error types, not query or source text.

Transcript contents remain untrusted evidence. The next agent checkpoint must add
bounded tool calls, an overall request budget, prompt-injection handling, protected
chat inputs and validated structured answers. These tools alone do not implement
those agent protections or prove that generated claims are supported.

## Offline verification

```bash
.venv/bin/python -m pytest -q tests/integration/test_meeting_evidence.py
.venv/bin/ruff check src tests scripts
.venv/bin/ruff format --check src tests scripts
```

Tests use real Flask uploads, SQLite and chunk preparation with synthetic content;
OpenAI, PII masking and Milvus transport are replaced by doubles. No development
credentials or remote collection writes are needed.
