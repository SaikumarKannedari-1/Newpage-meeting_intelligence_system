"""Coordinate scoped Q&A, durable retries, answer review and server-only provider lifecycles."""

import logging
from time import perf_counter

from werkzeug.exceptions import Conflict, HTTPException

from ai_services.config.guardrails import GuardrailSettings
from ai_services.guardrails.rails import (
    GuardrailDeclined,
    GuardrailRunner,
    build_guard,
    declined_answer,
)
from ai_services.observability.context import bound_log_fields
from ai_services.observability.context import request_id as http_request_id
from ai_services.observability.qa_tracing import annotate, observation, record_failure
from ai_services.retrieval.budget import RequestBudget
from ai_services.retrieval.evidence import MeetingEvidence
from ai_services.retrieval.scope import MeetingScope
from ai_services.storage.qa_exchanges import QAExchanges
from ai_services.workflows.answer_validation import validate_answer
from ai_services.workflows.qa_agent import MeetingQAAgent

logger = logging.getLogger(__name__)


def usage_summary(agents) -> str:
    """Format a question's model-call and token totals, summed over every attempt's agent.

    Agents injected by tests may not track usage, so absent counters read as zero.
    """

    def total(field: str) -> int:
        """Add one counter across all attempts."""
        return sum(getattr(getattr(agent, "usage", None), field, 0) for agent in agents)

    return (
        f"model_calls={total('model_calls')} input_tokens={total('input_tokens')} "
        f"output_tokens={total('output_tokens')} cached_tokens={total('cached_tokens')}"
    )


# Total time (seconds) a question may keep retrying: the durable lease is 420 s, so a retry only
# starts if a further full attempt could still finish inside it.
RETRY_DEADLINE_SECONDS = 400


class QAService:
    """Create fresh evidence state per request while using canonical application storage."""

    def __init__(
        self,
        store,
        milvus,
        config,
        *,
        agent_factory=MeetingQAAgent,
        evidence_factory=MeetingEvidence,
        validator=validate_answer,
        telemetry=None,
        guard=None,
    ):
        """Inject external boundaries for tests without browser-controlled demo or provider switches."""
        self.store, self.milvus, self.config = store, milvus, config
        self.agent_factory, self.evidence_factory, self.validator = (
            agent_factory,
            evidence_factory,
            validator,
        )
        self.exchanges = QAExchanges(store)
        self.telemetry = telemetry
        self._guard_override, self._guardrails_runner = guard, None

    def _guardrails(self) -> GuardrailRunner:
        """Build the guardrail runner on first use so a bad setting cannot break app startup."""
        if self._guardrails_runner is None:
            settings = GuardrailSettings.from_config(self.config)
            guard = (
                self._guard_override if self._guard_override is not None else build_guard(settings)
            )
            self._guardrails_runner = GuardrailRunner(guard, settings)
        return self._guardrails_runner

    def ask(
        self, session_id: str, request_id: str, question: str, meeting_ids: list[str]
    ) -> tuple[dict, bool]:
        """Answer or replay one exchange; keep all SQLite write transactions outside provider calls.

        Every service log line emitted while answering carries the session and exchange IDs.
        """
        started = perf_counter()
        with (
            observation(
                "meeting.question",
                connection=self.telemetry,
                metadata={
                    "session_id": session_id,
                    "exchange_id": request_id,
                    "request_id": http_request_id.get(),
                    "tenant_id": self.store.tenant_id,
                    "meetings": len(meeting_ids),
                },
            ),
            bound_log_fields(session_id=session_id, exchange_id=request_id),
        ):
            scope = MeetingScope(session_id, tuple(meeting_ids))
            claimed = self.exchanges.claim(scope, request_id, question, lease_seconds=420)
            if claimed["replayed"]:
                annotate(replayed=True)
                logger.info("qa.request_replayed")
                return claimed["answer"], True
            logger.info(
                "qa.request_started session_id=%s exchange_id=%s meetings=%s",
                session_id,
                request_id,
                len(meeting_ids),
            )
            used, attempt = [], 0
            while True:
                attempt += 1
                agent, evidence = None, None
                try:
                    agent = self.agent_factory(self.config)
                    evidence = self.evidence_factory(self.store, self.milvus, self.config, scope)
                    budget = RequestBudget(agent.settings.timeout, clock=agent.clock)
                    evidence.budget = budget
                    guardrails = self._guardrails()
                    # One input check per question (not per retry), and no work at all when off.
                    if attempt == 1 and guardrails.settings.mode != "off":
                        guardrails.check_input(
                            evidence.protect_query(question, scope.meeting_ids[0])
                        )
                    draft = agent.ask(
                        question,
                        evidence,
                        budget=budget,
                        history=self.exchanges.history(scope, request_id),
                        reserve_review=True,
                    )
                    # Draft text is still protected here: speaker names are restored only later.
                    guardrails.check_output("\n".join(claim.text for claim in draft.claims))
                    answer = self.validator(draft, evidence, agent, budget)
                    self.exchanges.finish(scope, request_id, claimed["attempt"], answer=answer)
                    annotate(
                        claims=len(answer["claims"]),
                        replayed=False,
                        answer_status=answer.get("status"),
                    )
                    logger.info(
                        "qa.request_complete session_id=%s exchange_id=%s claims=%s status=%s "
                        "omitted=%s attempts=%s duration_ms=%.0f %s",
                        session_id,
                        request_id,
                        len(answer["claims"]),
                        answer.get("status", "-"),
                        answer.get("omitted", 0),
                        attempt,
                        (perf_counter() - started) * 1000,
                        usage_summary([*used, agent]),
                    )
                    return answer, False
                except GuardrailDeclined as declined:
                    answer = declined_answer(declined.message)
                    self.exchanges.finish(scope, request_id, claimed["attempt"], answer=answer)
                    annotate(claims=1, replayed=False, answer_status="declined")
                    logger.info(
                        "qa.request_declined stage=%s rail=%s reason=%s attempts=%s duration_ms=%.0f %s",
                        declined.stage,
                        declined.decision.rail,
                        declined.decision.reason,
                        attempt,
                        (perf_counter() - started) * 1000,
                        usage_summary([*used, agent]),
                    )
                    return answer, False
                except Exception as error:
                    from ai_services.api.qa_errors import RETRYABLE_REASONS, public_qa_error

                    settings = getattr(agent, "settings", None)
                    if (
                        getattr(error, "reason", None) in RETRYABLE_REASONS
                        and attempt <= getattr(settings, "auto_retries", 1)
                        and perf_counter() - started + getattr(settings, "timeout", 120)
                        < RETRY_DEADLINE_SECONDS
                    ):
                        logger.warning(
                            "qa.auto_retry reason=%s failed_attempt=%s next_attempt=%s "
                            "duration_ms=%.0f",
                            error.reason,
                            attempt,
                            attempt + 1,
                            (perf_counter() - started) * 1000,
                        )
                        continue
                    public, _status = public_qa_error(error)
                    record_failure(error, error_code=public["code"])
                    logger.error(
                        "qa.request_failed session_id=%s exchange_id=%s error_type=%s "
                        "error_code=%s reason=%s attempts=%s duration_ms=%.0f %s",
                        session_id,
                        request_id,
                        type(error).__name__,
                        public["code"],
                        getattr(error, "reason", "-"),
                        attempt,
                        (perf_counter() - started) * 1000,
                        usage_summary([*used, agent]),
                    )
                    try:
                        self.exchanges.finish(scope, request_id, claimed["attempt"], error=public)
                    except (Conflict, HTTPException):
                        pass  # Deletion or a newer lease must never be undone by this failed attempt.
                    raise
                finally:
                    if evidence is not None:
                        evidence.close()
                    if agent is not None:
                        agent.close()
                        used.append(agent)
