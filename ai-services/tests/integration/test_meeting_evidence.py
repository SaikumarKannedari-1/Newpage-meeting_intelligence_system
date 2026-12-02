"""Exercise read-only evidence tools against real uploads/SQLite with offline provider doubles."""

import json
import logging
import re
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from pydantic import ValidationError
from pymilvus.client.search_result import Hit

from ai_services.guardrails.privacy import PrivacyError
from ai_services.ingestion.embeddings import EmbeddingError
from ai_services.ingestion.preparation import prepare_meeting
from ai_services.retrieval.evidence import (
    CANDIDATE_POOL,
    DENSE_WEIGHT,
    RRF_SMOOTHING,
    MeetingEvidence,
    RetrievalError,
    hit_primary_key,
)
from ai_services.retrieval.scope import EvidenceUnavailable, MeetingScope
from ai_services.retrieval.tools import build_evidence_tools
from ai_services.storage.conversations import ConversationStore
from ai_services.storage.transcript_chunks import chunk_record
from tests.integration.test_durable_uploads import send
from tests.unit.test_section_chunking import IdentityMasker

SOURCE = b"## Planning\n[00:01] Priya: Friday was proposed.\n## Decision\n[00:01] Arun: Monday confirmed.\n## Follow-up\n[00:03] Priya: I will send the plan."


def make_hit(row, shape="sdk"):
    """Build a hit like the pinned SDK returns (PK keyed by field name) or the legacy ``id`` form."""
    if shape == "legacy":
        return {"id": row["chunk_id"], "distance": 0.1, "entity": row}
    return Hit({"chunk_id": row["chunk_id"], "distance": 0.1, "entity": row}, pk_name="chunk_id")


class SearchClient:
    """Record native SDK calls and return independently filtered synthetic stored chunks."""

    def __init__(self, records):
        """Keep test records mutable to simulate deletion, corruption and service failures."""
        self.records = records
        self.search_calls, self.context_calls = [], []
        self.after_search = None
        self.after_context = None
        self.failure = False
        self.override = None
        self.hit_shape = "sdk"

    def selected(self, expression):
        """Evaluate the fixed exact-scope equality predicates used by the adapter."""
        fields = {
            key: json.loads(value)
            for key, value in re.findall(
                r'(tenantid|sessionid|meeting_id) == ("[^"]*")', expression
            )
        }
        assert set(fields) == {"tenantid", "sessionid", "meeting_id"}
        return [
            deepcopy(row)
            for row in self.records
            if all(row[key] == value for key, value in fields.items())
        ]

    def hybrid_search(self, **kwargs):
        """Return SDK-shaped hybrid hits, checking both paths carry identical scope filters."""
        self.search_calls.append(kwargs)
        if self.failure:
            raise RuntimeError("private-provider-secret")
        *dense_requests, sparse = kwargs["reqs"]
        assert all(request.expr == sparse.expr for request in dense_requests)
        rows = self.selected(sparse.expr)[: kwargs["limit"]]
        if self.after_search:
            self.after_search()
        if self.override is not None:
            return self.override
        return [[make_hit(row, self.hit_shape) for row in rows]]

    def query(self, **kwargs):
        """Read bounded neighboring indices under the same meeting scope as search."""
        self.context_calls.append(kwargs)
        if self.failure:
            raise RuntimeError("private-provider-secret")
        low = int(re.search(r"chunk_index >= (\d+)", kwargs["filter"])[1])
        high = int(re.search(r"chunk_index <= (\d+)", kwargs["filter"])[1])
        rows = [row for row in self.selected(kwargs["filter"]) if low <= row["chunk_index"] <= high]
        if self.after_context:
            self.after_context()
        return list(reversed(rows))


@pytest.fixture
def evidence_setup(app, client):
    """Create two uploaded meetings and real prepared records without embeddings or cloud writes."""
    session = str(uuid4())
    response = send(
        client,
        session,
        [{"id": str(uuid4()), "content": SOURCE}, {"id": str(uuid4()), "content": SOURCE}],
    )
    assert response.status_code == 201
    ids = tuple(item["id"] for item in response.json["files"])
    store = app.extensions["conversation_store"]
    records = [
        chunk_record(chunk)
        for meeting in ids
        for chunk in prepare_meeting(store, session, meeting, app.config, masker=IdentityMasker())
    ]
    with store._connection(write=True) as connection:
        connection.execute("UPDATE meeting SET ingestion_status='ready'")
    search = SearchClient(records)
    milvus = Mock()
    milvus.settings = SimpleNamespace(collection_name="meeting_transcript_chunks", timeout=2)
    milvus.get_client.return_value = search
    embedder = Mock()
    embedder.embed.return_value = [[0.1] * 1536]
    service = MeetingEvidence(
        store,
        milvus,
        app.config,
        MeetingScope(session, ids),
        embedder=embedder,
        masker=IdentityMasker(),
    )
    return service, search, ids, session


def test_hybrid_tools_scope_queries_and_preserve_exact_turn_ids(evidence_setup):
    """Use real SDK request objects, balanced coverage and source IDs despite identical timestamps."""
    service, search, ids, session = evidence_setup
    tools = build_evidence_tools(service)
    result = tools[0].invoke({"query": "What did Priya agree?", "limit_per_meeting": 2})
    assert result["exhaustive"] is False
    assert result["coverage"] == [{"meeting_id": meeting, "returned_chunks": 2} for meeting in ids]
    assert len(result["chunks"]) == 4
    first, second = result["chunks"][:2]
    assert first["citations"][0]["timestamp"] == second["citations"][0]["timestamp"] == "00:01"
    assert first["citations"][0]["turn_id"] != second["citations"][0]["turn_id"]
    assert first["citations"][0]["line_start"] == 2
    assert second["citations"][0]["line_start"] == 4
    assert "Priya" not in json.dumps(result)
    service.embedder.embed.assert_called_with(["What did Speaker 1 agree?"])
    for call in search.search_calls:
        *dense_requests, sparse = call["reqs"]
        dense = dense_requests[0]
        assert dense.anns_field == "dense_vector" and sparse.anns_field == "sparse_vector"
        assert sparse.data == ["What did Speaker 1 agree?"]
        assert session in dense.expr and service.store.tenant_id in dense.expr
        assert call["consistency_level"] == "Strong" and call["timeout"] == 2
        assert "dense_vector" not in call["output_fields"]
    context = tools[1].invoke({"chunk_id": second["chunk_id"], "radius": 1})
    assert [chunk["chunk_index"] for chunk in context["chunks"]] == [0, 1, 2]
    assert all(chunk["meeting_id"] == ids[0] for chunk in context["chunks"])
    with service.store._connection() as connection:
        assert connection.execute("SELECT count(*) FROM conversation").fetchone()[0] == 0
        assert connection.execute("SELECT count(*) FROM meeting").fetchone()[0] == 2


def test_monday_only_scope_and_unknown_context_ids(evidence_setup):
    """Restrict tools to the bound selection, including later context requests."""
    service, search, ids, session = evidence_setup
    service.scope = MeetingScope(session, (ids[0],))
    result = service.search("What was agreed?")
    assert {chunk["meeting_id"] for chunk in result["chunks"]} == {ids[0]}
    assert len(search.search_calls) == 1
    with pytest.raises(EvidenceUnavailable, match="Search the selected"):
        service.context(
            next(row["chunk_id"] for row in search.records if row["meeting_id"] == ids[1])
        )
    assert not search.context_calls


@pytest.mark.parametrize("status", ["pending", "indexing", "failed", "deleted", "other_session"])
def test_unavailable_selection_fails_before_any_provider_call(evidence_setup, status):
    """Never silently drop inaccessible or unready selected attachments from an answer scope."""
    service, search, ids, _ = evidence_setup
    with service.store._connection(write=True) as connection:
        if status == "deleted":
            connection.execute(
                "UPDATE meeting SET is_active_data=FALSE WHERE meeting_id=?", (ids[1],)
            )
        elif status == "other_session":
            connection.execute(
                "UPDATE meeting SET sessionid=? WHERE meeting_id=?", (str(uuid4()), ids[1])
            )
        else:
            connection.execute(
                "UPDATE meeting SET ingestion_status=? WHERE meeting_id=?", (status, ids[1])
            )
    with pytest.raises(EvidenceUnavailable):
        service.search("What changed?")
    assert not search.search_calls
    service.embedder.embed.assert_not_called()


def test_wrong_tenant_cannot_access_uploaded_meetings(evidence_setup):
    """A second tenant sharing the database cannot use the first tenant's session or IDs."""
    service, search, _, _ = evidence_setup
    other = ConversationStore(str(service.store.engine.url), tenant_id=str(uuid4()))
    try:
        service.store = other
        with pytest.raises(EvidenceUnavailable):
            service.search("What changed?")
        assert not search.search_calls
    finally:
        other.engine.dispose()


@pytest.mark.parametrize("operation", ["search", "context"])
def test_deletion_during_remote_read_discards_all_evidence(evidence_setup, operation):
    """Recheck authoritative availability after network operations, including context expansion."""
    service, search, ids, _session = evidence_setup
    target = (
        service.search("What changed?")["chunks"][0]["chunk_id"] if operation == "context" else None
    )

    def delete_meeting():
        """Simulate a concurrent committed deletion while the remote read is in flight."""
        with service.store._connection(write=True) as connection:
            connection.execute(
                "UPDATE meeting SET is_active_data=FALSE WHERE meeting_id=?", (ids[0],)
            )

    setattr(search, f"after_{operation}", delete_meeting)
    with pytest.raises(EvidenceUnavailable):
        service.context(target) if operation == "context" else service.search("What changed?")


@pytest.mark.parametrize(
    "corruption",
    ["tenantid", "sessionid", "meeting_id", "chunk_id", "turn", "line", "version", "policy"],
)
def test_corrupt_or_cross_scope_evidence_is_rejected(evidence_setup, corruption):
    """Independently validate response scope and original source coordinates even if Milvus misbehaves."""
    service, search, _, _ = evidence_setup
    row = deepcopy(search.records[0])
    if corruption in {"tenantid", "sessionid", "meeting_id", "chunk_id"}:
        row[corruption] = str(uuid4())
    elif corruption == "turn":
        row["meta_data"]["fragments"][0]["turn_id"] = "fabricated-turn"
    elif corruption == "line":
        row["meta_data"]["fragments"][0]["line_start"] = 999
    else:
        row["meta_data"]["chunker_version" if corruption == "version" else "pii_policy"] = (
            "unexpected"
        )
    search.override = [[{"id": row["chunk_id"], "entity": row}]]
    with pytest.raises(RetrievalError):
        service.search("What changed?")


def test_empty_search_is_not_service_failure_or_proof_of_absence(evidence_setup):
    """Represent a successful empty retrieval explicitly without inventing facts about deadlines."""
    service, search, _, _ = evidence_setup
    search.records = []
    result = service.search("Was a due date recorded?")
    assert result["chunks"] == [] and result["exhaustive"] is False
    assert all(item["returned_chunks"] == 0 for item in result["coverage"])


@pytest.mark.parametrize("operation", ["search", "context", "embedding"])
def test_provider_failures_are_sanitized_and_not_empty_evidence(evidence_setup, operation, caplog):
    """Separate unavailable services from insufficient evidence without logging question or provider text."""
    service, search, _, _ = evidence_setup
    target = service.search("What changed?")["chunks"][0]["chunk_id"]
    if operation == "embedding":
        service.embedder.embed.return_value = [[0.1] * 3]
    else:
        search.failure = True
    with pytest.raises((RetrievalError, EmbeddingError)) as error:
        service.context(target) if operation == "context" else service.search("private-question")
    assert "private-provider-secret" not in str(error.value) + caplog.text
    assert "private-question" not in caplog.text


def test_tools_reject_scope_injection_and_invalid_arguments(evidence_setup):
    """Expose only bounded search/context arguments to the future agent."""
    service, search, _, _ = evidence_setup
    search_tool, context_tool = build_evidence_tools(service)
    for arguments in (
        {"query": "question", "tenantid": str(uuid4())},
        {"query": "question", "limit_per_meeting": 100},
        {"query": "question", "limit_per_meeting": True},
    ):
        with pytest.raises(ValidationError):
            search_tool.invoke(arguments)
    with pytest.raises(ValidationError):
        context_tool.invoke({"chunk_id": "not-an-id", "radius": 3})
    assert not search.search_calls


@pytest.mark.parametrize(
    "ids", [(), ("invalid",), (str(uuid4()),) * 2, tuple(str(uuid4()) for _ in range(11))]
)
def test_invalid_scope_is_rejected(ids):
    """Reject empty, malformed, duplicate and over-limit selections without service access."""
    with pytest.raises(EvidenceUnavailable):
        MeetingScope(str(uuid4()), ids)


def test_query_masking_uses_identical_text_for_dense_and_sparse_search(evidence_setup):
    """Protect non-speaker PII after local alias mapping and before either external search path."""
    service, search, _, _ = evidence_setup
    service.masker = Mock()
    service.masker.mask.return_value = "Ask Speaker 1 about <EMAIL_ADDRESS>"
    service.search("Ask Priya about private@example.test")
    service.masker.mask.assert_called_with("Ask Speaker 1 about private@example.test")
    service.embedder.embed.assert_called_with(["Ask Speaker 1 about <EMAIL_ADDRESS>"])
    assert all(
        call["reqs"][-1].data == ["Ask Speaker 1 about <EMAIL_ADDRESS>"]
        for call in search.search_calls
    )


def test_masking_failure_stops_before_external_search(evidence_setup):
    """Fail closed if query preparation cannot apply the configured local privacy policy."""
    service, search, _, _ = evidence_setup
    service.masker = Mock()
    service.masker.mask.side_effect = PrivacyError("Local PII masking failed.")
    with pytest.raises(PrivacyError):
        service.search("What did Priya agree?")
    service.embedder.embed.assert_not_called()
    assert not search.search_calls


def test_deletion_during_embedding_prevents_milvus_search(evidence_setup):
    """Check availability between external calls rather than only after the entire search."""
    service, search, ids, _ = evidence_setup

    def delete_while_embedding(texts):
        """Commit an independent deletion before the embedding provider returns."""
        with service.store._connection(write=True) as connection:
            connection.execute(
                "UPDATE meeting SET is_active_data=FALSE WHERE meeting_id=?", (ids[0],)
            )
        return [[0.1] * 1536]

    service.embedder.embed.side_effect = delete_while_embedding
    with pytest.raises(EvidenceUnavailable):
        service.search("What changed?")
    assert not search.search_calls


def test_missing_cited_chunk_is_unavailable_even_when_neighbors_exist(evidence_setup):
    """Do not substitute a neighboring passage when the specifically cited chunk has disappeared."""
    service, search, _, _ = evidence_setup
    target = service.search("What changed?")["chunks"][1]["chunk_id"]
    search.records = [row for row in search.records if row["chunk_id"] != target]
    with pytest.raises(EvidenceUnavailable, match="no longer available"):
        service.context(target)


@pytest.mark.parametrize("payload", [None, [], [[], []], [[{"id": "bad", "entity": {}}]]])
def test_malformed_search_responses_fail_safely(evidence_setup, payload):
    """Reject malformed SDK responses rather than treating them as legitimate empty evidence."""
    service, search, _, _ = evidence_setup
    search.hybrid_search = Mock(return_value=payload)
    with pytest.raises(RetrievalError):
        service.search("What changed?")


def test_search_accepts_real_sdk_hits_keyed_by_primary_field_name(evidence_setup):
    """Regression: pymilvus 3 hits expose ``chunk_id``, not ``id``, and must not be rejected."""
    service, search, _, _ = evidence_setup
    assert "id" not in make_hit(search.records[0])
    result = service.search("What changed?")
    assert result["chunks"]
    assert all(item["returned_chunks"] > 0 for item in result["coverage"])


def test_search_still_accepts_legacy_id_keyed_hits(evidence_setup):
    """Keep compatibility with SDK versions that report the primary key under ``id``."""
    service, search, _, _ = evidence_setup
    search.hit_shape = "legacy"
    assert service.search("What changed?")["chunks"]


def test_hit_primary_key_ignores_entity_fallback_of_sdk_hits():
    """Never let ``Hit.get`` borrow the entity's ID, which would make the ID check vacuous."""
    entity = {"chunk_id": "entity-id"}
    assert hit_primary_key(Hit({"distance": 0.1, "entity": entity}, pk_name="chunk_id")) is None
    assert hit_primary_key({"chunk_id": "top", "id": "legacy", "entity": entity}) == "top"
    assert hit_primary_key({"id": "legacy", "entity": entity}) == "legacy"
    assert hit_primary_key({"entity": entity}) is None


@pytest.mark.parametrize(
    ("corrupt", "reason"),
    [
        (
            lambda hit: Hit({"distance": 0.1, "entity": hit["entity"]}, pk_name="chunk_id"),
            "hit_id_mismatch",
        ),
        (
            lambda hit: Hit({"chunk_id": "f" * 64, "entity": hit["entity"]}, pk_name="chunk_id"),
            "hit_id_mismatch",
        ),
    ],
)
def test_missing_or_wrong_hit_ids_are_rejected_and_logged(evidence_setup, caplog, corrupt, reason):
    """Fail closed on unverifiable hit IDs and log field names, never transcript text."""
    service, search, _, _ = evidence_setup
    original = search.hybrid_search

    def corrupted(**kwargs):
        """Corrupt only the first hit's own primary key in an otherwise valid response."""
        batches = original(**kwargs)
        batches[0][0] = corrupt(batches[0][0])
        return batches

    search.hybrid_search = corrupted
    with (
        caplog.at_level(logging.ERROR, logger="ai_services.retrieval.evidence"),
        pytest.raises(RetrievalError, match="inconsistent evidence IDs"),
    ):
        service.search("What changed?")
    assert f"reason={reason}" in caplog.text
    assert "hit_keys=" in caplog.text
    assert "Friday" not in caplog.text and "Monday" not in caplog.text


def test_duplicate_hits_are_rejected_and_logged(evidence_setup, caplog):
    """Reject a response that repeats one chunk instead of returning distinct evidence."""
    service, search, _, _ = evidence_setup
    original = search.hybrid_search

    def duplicated(**kwargs):
        """Repeat the first hit so the second copy reaches the duplicate check."""
        batches = original(**kwargs)
        batches[0] = [batches[0][0], batches[0][0]]
        return batches

    search.hybrid_search = duplicated
    with (
        caplog.at_level(logging.ERROR, logger="ai_services.retrieval.evidence"),
        pytest.raises(RetrievalError, match="inconsistent evidence IDs"),
    ):
        service.search("What changed?")
    assert "reason=duplicate_hit_id" in caplog.text


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        (None, "invalid_response_shape"),
        ([[], []], "invalid_response_shape"),
        ([["not-a-hit"]], "invalid_hit_shape"),
        ([[{"id": "bad", "entity": {}}]], "incompatible_source_references"),
    ],
)
def test_every_rejected_search_response_logs_a_reason(evidence_setup, caplog, payload, reason):
    """Ensure no retrieval validation failure is silent, so operators can name its cause."""
    service, search, _, _ = evidence_setup
    search.hybrid_search = Mock(return_value=payload)
    with (
        caplog.at_level(logging.ERROR, logger="ai_services.retrieval.evidence"),
        pytest.raises(RetrievalError),
    ):
        service.search("What changed?")
    assert f"retrieval.invalid_evidence reason={reason}" in caplog.text


def test_invalid_context_response_logs_a_reason(evidence_setup, caplog):
    """Log the context-expansion path's shape failure, which previously raised silently."""
    service, search, _, _ = evidence_setup
    target = service.search("What changed?")["chunks"][0]["chunk_id"]
    search.query = Mock(return_value=None)
    with (
        caplog.at_level(logging.ERROR, logger="ai_services.retrieval.evidence"),
        pytest.raises(RetrievalError, match="invalid surrounding evidence"),
    ):
        service.context(target)
    assert "reason=invalid_context_response" in caplog.text


def test_search_fetches_a_wide_pool_and_weights_dense_results(evidence_setup):
    """Fuse a 60-candidate pool per leg with dense counted twice, yet return only the requested few."""
    service, search, _, _ = evidence_setup
    result = service.search("What changed?", limit_per_meeting=2)
    for call in search.search_calls:
        *dense_requests, sparse = call["reqs"]
        assert len(dense_requests) == DENSE_WEIGHT and DENSE_WEIGHT > 1
        assert {request.limit for request in [*dense_requests, sparse]} == {CANDIDATE_POOL}
        assert CANDIDATE_POOL == 60
        assert len({tuple(request.data[0]) for request in dense_requests}) == 1
        assert call["ranker"].dict()["params"]["k"] == RRF_SMOOTHING
        assert call["limit"] == 2
    assert all(item["returned_chunks"] <= 2 for item in result["coverage"])


def test_candidate_pool_never_inflates_the_chunks_sent_to_the_model(evidence_setup):
    """Keep the wide fusion pool from leaking past the per-meeting result limit."""
    service, _, ids, _ = evidence_setup
    result = service.search("What changed?", limit_per_meeting=5)
    assert all(item["returned_chunks"] <= 5 for item in result["coverage"])
    assert len(result["chunks"]) <= 5 * len(ids)
