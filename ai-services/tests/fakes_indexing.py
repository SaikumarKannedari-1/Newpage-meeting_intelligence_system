"""Provide deterministic embedding and scoped Milvus doubles for offline ingestion tests."""

import json
import re
from copy import deepcopy
from types import SimpleNamespace

from pymilvus import MilvusException
from pymilvus.client.search_result import Hit

from ai_services.ingestion.embeddings import EmbeddingError


class FakeEmbedder:
    """Return deterministic vectors or fail a chosen batch without contacting a provider."""

    def __init__(self):
        """Retain synthetic calls only for batch/input assertions."""
        self.calls = []
        self.fail_on_call = None

    def embed(self, texts, *, timeout=None):
        """Generate vectors offline, accepting the production Q&A deadline argument."""
        self.calls.append(list(texts))
        if len(self.calls) == self.fail_on_call:
            raise EmbeddingError("Synthetic embedding failure; retry this meeting.")
        return [[0.01] * 1536 for _ in texts]


class FakeChunkClient:
    """Emulate upsert-by-ID, scoped reads, partial failures and visibility delays in memory."""

    def __init__(self):
        """Initialize isolated synthetic storage with explicit fault injection options."""
        self.records = {}
        self.writes = []
        self.queries = []
        self.fail_on_write = None
        self.hidden_reads = 0
        self.corruption = None
        self.after_write = None

    def upsert(self, **kwargs):
        """Persist complete records by ID, optionally failing after a partial batch write."""
        self.writes.append(deepcopy(kwargs))
        for record in kwargs["data"]:
            self.records[record["chunk_id"]] = deepcopy(record)
            if len(self.writes) == self.fail_on_write:
                raise MilvusException(message="private-provider-details")
        if self.after_write is not None:
            self.after_write()
        return {"upsert_count": len(kwargs["data"])}

    def query(self, **kwargs):
        """Read expected records under all scope predicates rather than returning a matching count."""
        self.queries.append(kwargs)
        if len(self.queries) <= self.hidden_reads:
            return []
        expression = kwargs["filter"]
        scopes = {
            key: json.loads(value) for key, value in re.findall(r'(\w+) == ("[^"]*")', expression)
        }
        identities = (
            json.loads(expression.split("chunk_id in ", 1)[1])
            if "chunk_id in " in expression
            else list(self.records)
        )
        rows = [
            {key: deepcopy(record[key]) for key in kwargs["output_fields"]}
            for identity in identities
            if (record := self.records.get(identity))
            and all(record[key] == value for key, value in scopes.items())
        ]
        if "chunk_index >= " in expression:
            low = int(re.search(r"chunk_index >= (\d+)", expression)[1])
            high = int(re.search(r"chunk_index <= (\d+)", expression)[1])
            rows = [row for row in rows if low <= row["chunk_index"] <= high]
        if rows and self.corruption:
            if self.corruption == "duplicate":
                rows = [rows[0], rows[0]]
            elif self.corruption == "same_count_wrong_id":
                rows[0]["chunk_id"] = "f" * 64
            elif self.corruption == "metadata":
                rows[0]["meta_data"]["embedding_model"] = "wrong-model"
            else:
                rows[0][self.corruption] = "incorrect-value"
        return rows

    def hybrid_search(self, **kwargs):
        """Return scoped deterministic candidates using real SDK requests without simulating relevance quality."""
        request = kwargs["reqs"][0]
        scopes = {
            key: json.loads(value) for key, value in re.findall(r'(\w+) == ("[^"]*")', request.expr)
        }
        records = sorted(self.records.values(), key=lambda row: row["chunk_index"])
        # Real pymilvus 3 hits key the primary key by its field name, not by "id".
        return [
            [
                Hit(
                    {
                        "chunk_id": row["chunk_id"],
                        "distance": 0.0,
                        "entity": {key: deepcopy(row[key]) for key in kwargs["output_fields"]},
                    },
                    pk_name="chunk_id",
                )
                for row in records
                if all(row[key] == value for key, value in scopes.items())
            ][: kwargs["limit"]]
        ]


class FakeMilvus:
    """Expose the existing connection interface while forbidding all schema mutation operations."""

    def __init__(self):
        """Share one synthetic store across close/reconnect and explicit indexing retries."""
        self.settings = SimpleNamespace(collection_name="meeting_transcript_chunks", timeout=3)
        self.client = FakeChunkClient()
        self.schema_checks = []
        self.closes = 0

    def validate_collection(self, dimension):
        """Record read-only preflight checks of the approved embedding dimension."""
        self.schema_checks.append(dimension)
        return {"readOnly": True}

    def get_client(self):
        """Return isolated synthetic persistence without initializing an SDK connection."""
        return self.client

    def close(self):
        """Simulate client reset while preserving already committed vector records."""
        self.closes += 1
