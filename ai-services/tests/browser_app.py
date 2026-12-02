"""Run real Flask/SQLite/LangGraph browser flows with explicitly synthetic local providers."""

import atexit
import os
from threading import Event, Thread

from ai_services.app import create_app
from tests.fakes import ReadyPreflight
from tests.fakes_indexing import FakeEmbedder, FakeMilvus
from tests.unit.test_section_chunking import IdentityMasker


class BrowserEmbedder(FakeEmbedder):
    """Allow a single synthetic failure per marked source for normal UI retry-flow tests."""

    def __init__(self):
        """Track marked synthetic input separately from production settings or provider behavior."""
        super().__init__()
        self.failed = set()

    def embed(self, texts):
        """Fail marked fixture text once, then generate the same deterministic test vectors on retry."""
        from ai_services.ingestion.embeddings import EmbeddingError

        for text in texts:
            if "SYNTHETIC_RETRY_ONCE" in text and text not in self.failed:
                self.failed.add(text)
                raise EmbeddingError("Synthetic embedding request failed. Retry this transcript.")
        return super().embed(texts)


def create_browser_app():
    """Start the optional test-owned worker; production Flask factories never launch workers."""
    app = create_app({"INGESTION_PREFLIGHT": ReadyPreflight()})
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
