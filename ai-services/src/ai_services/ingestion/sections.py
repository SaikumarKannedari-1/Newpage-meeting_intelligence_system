"""Find explicit transcript sections without guessing topics or calling a model."""

import re
from hashlib import sha256

HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$")
TRANSITION = re.compile(r"^(?:Next topic|Moving on to):\s+(.+?)(?:[.!?](?:\s|$)|$)", re.IGNORECASE)


def heading_title(line: str) -> str | None:
    """Recognize an optional Markdown heading and retain its literal title."""
    match = HEADING.fullmatch(line.strip())
    return match[1].strip() if match and match[1].strip() else None


def assign_sections(turns: list[dict], meeting_id: str) -> list[dict]:
    """Attach stable section identities using heading positions or explicit spoken transitions."""
    result = []
    section = {"title": "Transcript", "line": 0, "boundary": "default"}
    previous_heading = None
    for turn in turns:
        heading = turn.get("section")
        if heading and heading["line"] != previous_heading:
            section = {**heading, "boundary": "heading"}
            previous_heading = heading["line"]
        else:
            transition = TRANSITION.match(turn["text"])
            if transition:
                section = {
                    "title": transition[1].strip(),
                    "line": turn["lineNumber"],
                    "boundary": "spoken_transition",
                }
        identity = sha256(
            f"{meeting_id}:section:{section['line']}:{section['boundary']}".encode()
        ).hexdigest()
        result.append(
            {
                **turn,
                "sectionId": identity,
                "sectionTitle": section["title"],
                "sectionLine": section["line"],
                "sectionBoundary": section["boundary"],
            }
        )
    return result
