"""Run real Flask/SQLite/LangGraph browser flows with explicitly synthetic local providers."""

import atexit
import os
from threading import Event, Thread

from ai_services.app import create_app
from tests.fakes import ReadyPreflight
from tests.fakes_indexing import FakeEmbedder, FakeMilvus
from tests.fakes_qa import SyntheticChatModel
from tests.unit.test_section_chunking import IdentityMasker


class BrowserEmbedder(FakeEmbedder):
    """Allow a single synthetic failure per marked source for normal UI retry-flow tests."""

    def __init__(self):
        """Track marked synthetic input separately from production settings or provider behavior."""
        super().__init__()
        self.failed = set()

    def embed(self, texts, *, timeout=None):
        """Fail marked fixture text once, then generate the same deterministic test vectors on retry."""
        from ai_services.ingestion.embeddings import EmbeddingError

        for text in texts:
            if "SYNTHETIC_RETRY_ONCE" in text and text not in self.failed:
                self.failed.add(text)
                raise EmbeddingError("Synthetic embedding request failed. Retry this transcript.")
        return super().embed(texts)


def create_browser_app():
    """Start the optional test-owned worker; production Flask factories never launch workers."""
    # Guardrails stay off here: this server loads the developer's .env, and enabling them would send
    # synthetic browser-test text to the real guardrail model with the real API key.
    app = create_app(
        {
            "INGESTION_PREFLIGHT": ReadyPreflight(),
            "LANGFUSE_ENABLED": False,
            "GUARDRAILS_MODE": "off",
        }
    )
    if os.environ.get("BROWSER_INGESTION_WORKER") == "true":
        from ai_services.ingestion.indexing import TranscriptIndexer
        from ai_services.ingestion.worker import IngestionWorker

        milvus = FakeMilvus()
        config = {
            **app.config,
            "OPENAI_API_KEY": "synthetic-test-only",
            "MILVUS_VERIFY_INTERVAL": 0,
        }
        indexer = TranscriptIndexer(config, milvus, embedder=BrowserEmbedder())
        worker = IngestionWorker(
            app.extensions["conversation_store"],
            config,
            milvus,
            indexer=indexer,
            masker=IdentityMasker(),
        )
        from ai_services.retrieval.evidence import MeetingEvidence
        from ai_services.workflows.qa_agent import MeetingQAAgent
        from ai_services.workflows.qa_service import QAService

        def agent_factory(settings):
            """Use the real agent loop with explicit synthetic chat decisions in the test server only."""
            return MeetingQAAgent(
                {
                    **settings,
                    "OPENAI_CHAT_MODEL": "synthetic-model",
                    "OPENAI_API_KEY": "synthetic-test-only",
                },
                model=SyntheticChatModel(),
            )

        def evidence_factory(store, connection, settings, scope):
            """Use real scoped retrieval/validation over test-owned indexed records."""
            return MeetingEvidence(
                store, milvus, settings, scope, embedder=FakeEmbedder(), masker=IdentityMasker()
            )

        app.extensions["qa_service"] = QAService(
            app.extensions["conversation_store"],
            milvus,
            config,
            agent_factory=agent_factory,
            evidence_factory=evidence_factory,
        )
        stop = Event()
        atexit.register(stop.set)

        def run_worker():
            """Run the real durable graph lifecycle with only external providers replaced."""
            try:
                worker.run(stop=stop, poll_interval=0.05)
            finally:
                worker.close()

        Thread(target=run_worker, daemon=True, name="synthetic-ingestion-worker").start()
    return app
