"""Provide explicitly synthetic model decisions for offline API/browser integration, never production."""

import json

from langchain_core.messages import AIMessage, ToolMessage

from ai_services.retrieval.evidence import EvidenceChunk
from ai_services.workflows.answer_validation import cited_passage


class SyntheticChatModel:
    """Follow a small synthetic test vocabulary; this is not an implementation of meeting Q&A."""

    def __init__(self):
        """Keep response flags local to one test request without using provider credentials."""
        self.tool_names = []
        self.reject_review = False
        self.corrupt_quote = False
        self.after_review = None
        self.before_invoke = None
        self.calls = 0

    def bind_tools(self, tools, **kwargs):
        """Record the production tool definitions used by each agent/reviewer invocation."""
        self.tool_names = [tool.name for tool in tools]
        return self

    def response(self, name, args):
        """Return native tool-call objects with unique IDs within this question."""
        return AIMessage(
            content="", tool_calls=[{"id": f"synthetic-{self.calls}", "name": name, "args": args}]
        )

    def invoke(self, messages, **kwargs):
        """Generate fixture-specific tool decisions or review flags using only supplied protected evidence."""
        self.calls += 1
        if self.before_invoke:
            self.before_invoke()
        if self.tool_names == ["review_answer"]:
            items = json.loads(messages[-1].content)["claims_to_review"]
            if self.after_review:
                self.after_review()
            return self.response(
                "review_answer",
                {
                    "claims": [
                        {"claim_index": item["claim_index"], "supported": not self.reject_review}
                        for item in items
                    ]
                },
            )
        results = [message for message in messages if isinstance(message, ToolMessage)]
        if not results:
            return self.response(
                "search_meetings", {"query": "submitted question", "limit_per_meeting": 5}
            )
        question = json.loads(messages[1].content)["question_by_meeting"][0]["question"].lower()
        chunks = [
            EvidenceChunk.model_validate(item)
            for item in json.loads(results[-1].content)["untrusted_meeting_evidence"]["chunks"]
        ]
        passages = [
            (chunk, coordinate, cited_passage(chunk, coordinate.turn_id).strip())
            for chunk in chunks
            for coordinate in chunk.citations
        ]
        claims = []

        def add(text, sources):
            """Cite exact fixture passages, optionally corrupting a quote for negative tests."""
            claims.append(
                {
                    "text": text,
                    "kind": "evidence",
                    "citations": [
                        {
                            "chunk_id": chunk.chunk_id,
                            "turn_id": coordinate.turn_id,
                            "quote": "fabricated-quote" if self.corrupt_quote else passage,
                        }
                        for chunk, coordinate, passage in sources
                    ],
                }
            )

        monday = [item for item in passages if "agreed to launch the pilot on Friday" in item[2]]
        cancelled = [item for item in passages if "Friday is off" in item[2]]
        owner = [item for item in passages if "send the revised plan" in item[2]]
        if "agreed on monday" in question:
            if monday:
                add("The Friday pilot launch was agreed in the planning meeting.", monday[:1])
        elif "revised plan" in question and question.startswith("who"):
            if owner:
                add(
                    "{{speaker:" + owner[0][1].turn_id + "}} owns sending the revised plan.",
                    owner[:1],
                )
        elif "pilot" in question or "launch" in question:
            if monday:
                add("The Friday pilot launch was agreed in the planning meeting.", monday[:1])
            if cancelled:
                add("The Friday launch was cancelled in the follow-up.", cancelled[:1])
                add("The replacement launch date remains unconfirmed.", cancelled[:1])
            if owner:
                add(
                    "{{speaker:" + owner[0][1].turn_id + "}} owns sending the revised plan.",
                    owner[:1],
                )
            claims.append(
                {
                    "text": "Unknown action deadline.",
                    "kind": "limitation",
                    "missing_detail": "deadline",
                    "citations": [],
                }
            )
        elif "share the notes" in question:
            owners = [item for item in passages if "share the notes" in item[2]]
            if owners:
                add("{{speaker:" + owners[0][1].turn_id + "}} will share the notes.", owners[:1])
        elif any(term in question for term in ("discuss", "reviewed", "proposal")) and passages:
            add(passages[0][2], passages[:1])
        if not claims:
            claims = [
                {
                    "text": "This detail is not established by retrieved evidence.",
                    "kind": "limitation",
                    "citations": [],
                }
            ]
        return self.response(
            "submit_answer",
            {
                "status": "answered"
                if any(claim["kind"] == "evidence" for claim in claims)
                else "insufficient_evidence",
                "claims": claims,
            },
        )
