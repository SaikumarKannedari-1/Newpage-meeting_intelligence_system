# Meeting Intelligence

Upload meeting transcripts, ask questions, and check each answer against the original conversation.

## What you need

- Python 3.12.
- Node.js 22 or newer, with npm.
- An OpenAI API key with access to a chat model and `text-embedding-3-small`.
- A Zilliz/Milvus database with the `meeting_transcript_chunks` collection. Use the project's [collection schema](ai-services/src/ai_services/config/milvus_schema.py), with 1536-dimensional embeddings and BM25 support.

## Quick setup

### 1. Get the code

```bash
git clone https://github.com/SaikumarKannedari-1/Newpage-meeting_intelligence_system.git
cd Newpage-meeting_intelligence_system
```

If you already have the project, start from its root folder.

### 2. Set up the backend

If you already have a `.venv` or `.env`, reuse them and skip the matching creation or copy command below.

```bash
cd ai-services
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
cp .env.example .env
PYTHONPATH=src python scripts/prepare_tokenizer.py
```

The install includes the local language model used for PII masking. The last command downloads the tokenizer needed for chunking transcripts. Run it once during setup.

Open `ai-services/.env` and fill in these values:

```dotenv
OPENAI_API_KEY=your_openai_key
OPENAI_CHAT_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
MILVUS_URI=https://your-cluster-endpoint
MILVUS_TOKEN=your_zilliz_key
MILVUS_DB_NAME=default
MILVUS_COLLECTION_NAME=meeting_transcript_chunks
MILVUS_EMBEDDING_DIMENSION=1536
```

Use a chat model your OpenAI key can access. Leave `DATABASE_URL` blank to use local SQLite. Keep credentials in `.env` and out of Git.

### 3. Start the backend

From `ai-services/`, with the virtual environment active:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 5000
```

This starts the API at `http://127.0.0.1:5000` and the ingestion worker together. Keep this terminal open. You do not need to start the worker separately.

`--host 0.0.0.0` lets other devices on your network reach the API, and the API has no login. If you only need it on this computer, use `--host 127.0.0.1`.

Run a single uvicorn process (the default), because the worker allows only one instance at a time. If you prefer a supervised launcher, `python scripts/run_backend.py` starts the same two services; use one command or the other, not both. To run the worker yourself, or to learn how shutdown and `--reload` behave, see [Serving with uvicorn](ai-services/README.md#serving-with-uvicorn).

SQLite is created automatically on the first run. If you have an older database with a different schema, follow the [migration instructions](ai-services/README.md#migrate-the-legacy-database) before restarting.

### 4. Start the frontend

Open a second terminal at the project root. Skip the copy command if you already have `FE/.env`.

```bash
cd FE
npm ci
cp .env.example .env
npm run dev
```

Keep your existing frontend `.env` if you already have one. Its `API_PROXY_TARGET` should point to `http://127.0.0.1:5000`.

Open the URL printed by Vite, usually `http://localhost:5173`.

## Try it

Use **Attach transcript**, choose a file, review the preview, and confirm the upload. Wait until it shows **Ready**, then ask a question and click a citation to check the source.

You can upload TXT, DOCX, or VTT files. VDT is also accepted when its contents are valid WebVTT. Each conversation allows up to 10 files and 15 MiB in total.

For a quick test, save this as `meeting.txt`:

```text
[00:01] Priya: We agreed to launch on Monday.
[00:02] Arun: I'll own the rollout checklist.
```

Then ask: **When are we launching, and who owns the checklist?**

## Screenshots

These show the app with sample meetings.

![The Upload transcript dialog showing monday-planning.txt with an editable meeting title and date, and a preview of two parsed turns from Priya and Ravi](docs/screenshots/desktop-upload-preview.png)

*Upload preview: the file is parsed and each turn is listed, with an editable meeting title and date, before you confirm the upload.*

![A conversation about two meetings: an answer with four claims, each followed by a citation chip, a note about a detail that could not be found, and the original Wednesday follow-up transcript in the Evidence panel](docs/screenshots/laptop-conversation.png)

*Conversation: each claim in the answer carries a citation chip with the meeting day and time. The Evidence panel on the right shows the original transcript, and the amber note says what the answer could not confirm.*

## How it works

Three views of the same system: the parts and how they connect, what happens when someone asks a
question, and what happens when a transcript is uploaded. The diagrams use
[Mermaid](https://mermaid.js.org/), which GitHub renders automatically. In VS Code, use a
Markdown preview extension that supports Mermaid.

Colour key for the flow diagrams:

- **Amber** diamonds are the NeMo guardrails.
- **Green** steps happen only on this machine: original files stay local, and speaker labels and
  other personal details are masked before any text leaves it.
- **Purple outline** marks a stage that Langfuse records as a span (metadata only: stage name,
  duration, counts, token usage and IDs, never question, answer or transcript text).
- **Red** steps are declined or failed outcomes.

### System overview

```mermaid
flowchart LR
    user([User]) --> fe["Web app<br/>React + Vite"]
    fe -->|"/api via Vite proxy"| api

    subgraph backend["Backend: uvicorn app.main:app"]
        api["Flask API"]
        rails["NeMo Guardrails<br/>input + output rails<br/>(in-process)"]
        mask["Presidio PII masker<br/>(local)"]
        worker["Ingestion worker<br/>(child process)"]
    end

    api <--> db[("Local database<br/>SQLite by default<br/>conversations, meetings,<br/>original files")]
    worker <--> db
    api --> mask
    worker --> mask
    api --> rails
    api -->|"hybrid search"| milvus[("Zilliz / Milvus<br/>meeting_transcript_chunks")]
    worker -->|"upsert + read back"| milvus
    api -->|"chat + query embeddings"| openai["OpenAI<br/>chat model +<br/>text-embedding-3-small"]
    worker -->|"chunk embeddings"| openai
    rails -->|"self-check prompts"| openai
    api -.->|"metadata-only traces"| langfuse["Langfuse"]
    worker -.->|"metadata-only traces"| langfuse

    classDef guard fill:#fff4d6,stroke:#c99a2e,color:#5c4410
    classDef trace fill:#efe7fb,stroke:#7e57c2,color:#3b2466
    classDef store fill:#e3f2f1,stroke:#2f8f87,color:#124744
    classDef cloud fill:#eef1f4,stroke:#7b8794,color:#2f3b46
    class rails guard
    class langfuse trace
    class db,milvus store
    class openai cloud
```

The worker and the API are separate processes that share the local database. Only the API runs the
guardrails.

### Asking a question

```mermaid
flowchart TD
    q["User asks a question<br/>about the selected meetings"] --> claim["Save the exchange<br/>(a repeated request ID<br/>returns the stored answer)"]
    claim --> protect["Protect the question locally<br/>speakers become Speaker N, other PII masked"]
    protect --> gin{"Input rail<br/>NeMo self-check<br/>once per question"}
    gin -->|"blocked"| declined["Declined answer<br/>any draft is discarded"]
    gin -->|"allowed"| agent

    agent["Agent drafts an answer<br/>chat model, tool calling"] <--> search["Retrieve evidence<br/>embed question, Milvus hybrid search<br/>dense (weighted 2x) + BM25, RRF fusion"]
    agent --> gout{"Output rail<br/>NeMo self-check<br/>on protected draft text"}
    gout -->|"blocked"| declined
    gout -->|"allowed"| verify["Verify each claim<br/>its quote must match<br/>the cited transcript turn"]
    verify --> review["Independent reviewer<br/>removes unsupported claims"]
    review --> ok{"Any claim<br/>verified?"}
    ok -->|"yes"| restore["Restore real speaker names locally<br/>and note any omitted points"]
    restore --> save["Save the answer"]
    ok -->|"no"| retry{"Retryable failure<br/>and a retry left?"}
    retry -->|"yes: QA_AUTO_RETRIES<br/>(default 1), input rail not repeated"| agent
    retry -->|"no"| error["Friendly error message<br/>the question can be asked again"]

    declined --> savedecl["Save the declined answer"]
    save --> show["Show the answer<br/>citations open the transcript"]
    savedecl --> show
    error --> show

    classDef guard fill:#fff4d6,stroke:#c99a2e,color:#5c4410
    classDef local fill:#e3f4e8,stroke:#3d9a5b,color:#16472a
    classDef bad fill:#fde8e6,stroke:#d0584b,color:#6b1f18
    classDef traced stroke:#7e57c2,stroke-width:3px
    class gin,gout guard
    class protect,restore local
    class declined,error,savedecl bad
    class agent,search,verify,review,save,savedecl traced
```

How to read it:

- The input rail sees the protected question; the output rail sees the draft *before* real names are
  restored. Both follow `GUARDRAILS_MODE` (`off`, `shadow` or `enforce`). A block is a calm
  "declined" answer, never an error, and is never retried.
- The NeMo checks are **not** Langfuse spans. They are recorded in the logs
  (`qa.guardrail stage=... decision=...`).
- Local masking is a protection rather than a check. The NeMo rails run only when
  `GUARDRAILS_MODE` is `shadow` (log only) or `enforce`; the default is `off`. Claim verification and
  the independent reviewer always run.
- The Langfuse stage names are `qa.agent`, `retrieval.search`, `retrieval.context`,
  `query.embedding`, `qa.draft`, `answer.validation`, `qa.review` and `exchange.persist`.
  `answer.validation` carries Langfuse's *guardrail* type, but it is the claim verification and
  reviewer, not NeMo. `exchange.persist` covers saving any answer, declined ones included.

### Uploading a transcript

```mermaid
flowchart LR
    up["Attach transcript<br/>TXT, DOCX or VTT"] --> prev["Preview<br/>parse and validate"]
    prev --> confirm["Confirm the upload"]
    confirm --> save["Save the original file<br/>status: pending"]
    save --> claim["Worker claims the job"]
    claim --> parse["Step 1: Parse turns"]
    parse --> chunk["Step 2: Chunk by section<br/>alias speakers, mask PII locally"]
    chunk --> embed["Step 3: Embed with OpenAI<br/>upsert to Milvus"]
    embed --> verify["Step 4: Read every chunk back<br/>(strong consistency)"]

    verify -->|"all present"| ready["Status: Ready<br/>questions allowed"]
    verify -->|"missing"| failed["Status: Failed<br/>can be retried"]
    parse -->|"error"| failed
    chunk -->|"error"| failed
    embed -->|"error"| failed

    classDef local fill:#e3f4e8,stroke:#3d9a5b,color:#16472a
    classDef bad fill:#fde8e6,stroke:#d0584b,color:#6b1f18
    classDef traced stroke:#7e57c2,stroke-width:3px
    class chunk local
    class failed bad
    class parse,chunk,embed,verify traced
```

Only masked text is embedded and stored in Milvus. The original file stays in the local database, so
citations open the real transcript turn without sending it anywhere. The four steps are
the Langfuse spans `ingestion.load_and_parse`, `ingestion.prepare_chunks`,
`ingestion.embed_and_upsert` and `ingestion.verify`.

### Where data goes

| Component | Receives | Never receives |
| --- | --- | --- |
| OpenAI (chat and embeddings) | Masked chunk text, the protected question, protected draft claims | Original files, original speaker labels |
| NeMo self-check (via OpenAI) | The protected question; protected draft claim text | Original files, original speaker labels |
| Milvus | Masked chunk text, vectors, IDs, chunk metadata (masked source file name, section titles, token counts) | Original files, original speaker labels |
| Langfuse | IDs, stage names, durations, counts, statuses, token usage | Any question, answer, transcript or prompt text |
| Local database and files | Everything, including original files and unmasked previews | (stays on this machine) |

Speaker labels are always replaced with `Speaker N`. Other personal details (names in the text,
emails, phone numbers and so on) are masked by Presidio, a best-effort detector, so an unusual name
can occasionally slip through.

See also [guardrails](ai-services/docs/guardrails.md), [Langfuse setup](ai-services/docs/langfuse-setup.md) and the
[Q&A agent](ai-services/docs/qa-agent.md).

The same text is kept with the backend docs in [ai-services/docs/architecture.md](ai-services/docs/architecture.md).

## Optional settings

- **Langfuse:** set `LANGFUSE_ENABLED=true` and add your project keys and base URL in the backend `.env`. See [Langfuse setup](ai-services/docs/langfuse-setup.md).
- **NeMo Guardrails:** use `GUARDRAILS_MODE=shadow` to try input/output checks without blocking, or `enforce` to apply them. The default is `off`. See [guardrails setup](ai-services/docs/guardrails.md).

Restart the backend after changing its environment settings. To stop the app, press `Ctrl+C` in both terminals.
