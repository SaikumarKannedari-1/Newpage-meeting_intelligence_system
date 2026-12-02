"""Provide explicit offline substitutes for provider checks in HTTP and browser tests."""


class ReadyPreflight:
    """Stand in for external metadata access without bypassing production validation."""

    def require_ready(self):
        """Return the approved contract without sockets, credentials, or provider writes."""
        return {
            "status": "ready",
            "model": "text-embedding-3-small",
            "dimension": 1536,
            "collection": "meeting_transcript_chunks",
            "readOnly": True,
        }
