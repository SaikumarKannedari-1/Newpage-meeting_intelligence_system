# Architecture and flow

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

## 1. System overview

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

## 2. Asking a question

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

## 3. Uploading a transcript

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

## Where data goes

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

See also [guardrails](guardrails.md), [Langfuse setup](langfuse-setup.md) and the
[Q&A agent](qa-agent.md).
