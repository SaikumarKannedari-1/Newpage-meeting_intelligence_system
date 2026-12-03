# Step 7.3: tool-calling Q&A agent

Step 7 is now connected end to end. See [the current Step 7 handoff](step-7-handoff.md)
for the HTTP contract, UI flow, configuration and operations. The sections below
describe the earlier agent-only review checkpoint.

This checkpoint adds a synchronous tool-calling agent, not an HTTP endpoint.
It leaves Flask, React, ingestion and conversation records unchanged. No model
requests run at startup. Automated verification uses model/transport doubles only.

## Server configuration

Use the existing backend `OPENAI_API_KEY` and set `OPENAI_CHAT_MODEL` to an available
tool-capable OpenAI chat model. There is deliberately no implicit chat model choice.
Load `.env` into the future application configuration before constructing the agent;
the existing Flask factory will be connected during the API checkpoint.

The example environment declares these bounded defaults:

| Setting | Default | Meaning |
| --- | --- | --- |
| OPENAI_CHAT_TIMEOUT | 30 | Timeout per chat call, further capped by remaining budget |
| QA_MAX_MODEL_CALLS | 6 | Maximum chat decisions, including answer submission |
| QA_MAX_TOOL_CALLS | 6 | Maximum evidence calls; answer submission is not an evidence call |
| QA_TIMEOUT_SECONDS | 120 | Cooperative deadline across preparation, models and tools |
| QA_MAX_CONTEXT_TOKENS | 24000 | Local context budget including output allowance and margin |
| QA_MAX_OUTPUT_TOKENS | 1500 | Completion cap per chat decision |
| GUARDRAILS_MODE | off | `off`, `shadow` (log decisions only) or `enforce` (decline blocked requests); see guardrails.md |
| GUARDRAILS_ON_ERROR | open | If a rail itself errors while enforcing: `open` allows the request (logged), `closed` declines it |
| GUARDRAILS_TIMEOUT_SECONDS | 10 | Upper bound a guard adapter should allow one rail check (0-60) |
| GUARDRAILS_CONFIG_PATH | config/guardrails | Directory with the guardrail engine's own configuration |
| QA_AUTO_RETRIES | 1 | Extra attempts (0-2) when a verification check rejects the model's answer; 0 disables |

The deadline is checked between blocking operations. It caps chat, embedding and
evidence-read timeouts, but is not a hard interrupt for local NLP, SQLite or the
existing multi-call Milvus schema-validation operation. Late output is rejected.
Input counting uses the installed local `cl100k_base` tokenizer plus a formatting
margin; it is a defensive application budget, not an exact context calculation for
every configurable chat model. Provider context limits still apply.

## Intended request lifecycle

```python
scope = MeetingScope(session_id, tuple(selected_meeting_ids))
evidence = MeetingEvidence(store, milvus, config, scope)
agent = MeetingQAAgent(config)
try:
    draft = agent.ask(question, evidence)
finally:
    agent.close()
    evidence.close()
```

The injected chat and embedding clients remain owned by their caller. Use fresh
evidence instances per attempt; do not share their issued-ID registry across users
or questions. The agent retains no conversation messages between calls, and there
is no graph checkpoint, database write or remote tracing. A later API checkpoint
will supply bounded, scope-appropriate conversation context for follow-up questions.

## Execution and draft output

1. Validate the selected active/ready SQLite scope. Prepare separately masked
   questions for each meeting, preserving local speaker aliases without sending
   original names, metadata files or transcript previews to the chat model.
2. Require the model to call `search_meetings` first. The backend uses the original
   submitted question for this search, so a model rewrite cannot remove a named
   speaker before local alias mapping. Search limits are still validated.
3. Let the model select subsequent searches, bounded context expansion or
   `submit_answer`. Execute exactly one tool per model turn; reject unknown tools,
   extra scope arguments, invalid/repeated call IDs and malformed responses.
4. Accept only a typed `DraftAnswer` with `answered` or `insufficient_evidence`
   status. Every evidence claim needs a citation. Each cited chunk/turn must have
   appeared in tool evidence returned during this attempt. Recheck active scope
   before returning, including after every chat call.

Draft claims contain `text`, `kind` (`evidence` or `limitation`) and citations with
`chunk_id` and `turn_id`. Retrieved evidence includes the supplied meeting date,
which may be empty. Do not infer a meeting date or chronological order when absent.
The next checkpoint will map these to frontend meeting/revision/turn citations.

The system prompt marks transcripts and tool results as untrusted data, distinguishes
proposals/decisions and action deadlines/launch dates, and forbids definitive absence
claims from partial search. These instructions and structural validation do not prove
semantic grounding or make prompt injection impossible. Step 7.4 must validate the
API-facing answer contract and citation support before this draft is served to React.
Original speaker-name restoration, persistence/retry semantics and live API wiring
are also deliberately outside this checkpoint.

No plain-text model response is accepted as a successful answer. Provider failures,
scope changes and budget exhaustion raise distinct sanitized errors; they are not
converted into insufficient-evidence answers. Logs record tool names, scope IDs,
counts and error types, never question text, transcript content or credentials.

The loop uses the installed ChatOpenAI `bind_tools`, AIMessage tool calls and matching
ToolMessage IDs, following the [LangChain tool-calling contract](https://github.com/langchain-ai/docs/blob/main/src/oss/langchain/models.mdx).

## Offline checks

```bash
.venv/bin/python -m pytest -q tests/integration/test_qa_agent.py
.venv/bin/python -m pytest -q
.venv/bin/ruff check src tests scripts
.venv/bin/ruff format --check src tests scripts
```

No live chat smoke test has been run for this checkpoint. No existing SQLite rows,
Zilliz chunks, credentials or running services are changed by the automated tests.
