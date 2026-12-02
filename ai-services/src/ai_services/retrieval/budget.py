"""Share cooperative deadlines across chat, embedding and evidence reads without background jobs."""

from time import monotonic


class QABudgetExceeded(RuntimeError):
    """End a bounded question attempt rather than returning a truncated or invented answer."""


class RequestBudget:
    """Cap each network operation by the time left in one question's overall deadline."""

    def __init__(self, seconds: float, *, clock=monotonic):
        """Inject a monotonic clock for deterministic timeout tests without sleeps."""
        self.clock = clock
        self.deadline = clock() + seconds

    def remaining(self, maximum: float) -> float:
        """Refuse to start another operation once the cooperative deadline has elapsed."""
        remaining = self.deadline - self.clock()
        if remaining <= 0:
            raise QABudgetExceeded(
                "The question exceeded its time budget. Retry with a more focused question."
            )
        return min(maximum, remaining)
