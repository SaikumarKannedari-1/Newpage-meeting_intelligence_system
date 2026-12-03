"""Keep the demo transcripts in docs/demo valid, so the README's walkthrough keeps working."""

from pathlib import Path

import pytest

from ai_services.ingestion.transcripts import parse_turns

DEMO_DIRECTORY = Path(__file__).resolve().parents[3] / "docs" / "demo"
SPEAKERS = {"Sarah", "Michael", "Elena", "Tom"}
# file name -> (turn count, section titles, facts that the README's sample questions rely on)
DEMOS = {
    "launch-planning.txt": (
        12,
        ["Launch date", "Owners and deadlines", "Risks and budget"],
        [
            "launch on Friday, March 14",
            "rollout checklist and finish it by Thursday noon",
            "payment provider's certification",
        ],
    ),
    "launch-follow-up.txt": (
        9,
        ["Status", "Updated owners and deadlines", "Next steps"],
        [
            "moving the launch to Tuesday, March 18",
            "rollout checklist deadline to Monday noon",
            "go or no-go meeting for Monday afternoon",
        ],
    ),
}


def load(name: str) -> list[dict]:
    """Parse one demo file with the same parser the upload preview uses."""
    path = DEMO_DIRECTORY / name
    if not path.exists():
        pytest.skip("the backend is checked out without the repository's docs/demo folder")
    return parse_turns(path.read_text(encoding="utf-8"), "demo", name)


@pytest.mark.parametrize("name", DEMOS)
def test_demo_transcript_parses_into_the_documented_turns_and_sections(name):
    """The README quotes the turn count and sections, so they must match the file."""
    expected_turns, expected_sections, _ = DEMOS[name]
    turns = load(name)
    assert len(turns) == expected_turns
    sections = list(dict.fromkeys(turn["section"]["title"] for turn in turns))
    assert sections == expected_sections
    assert {turn["speaker"] for turn in turns} == SPEAKERS


@pytest.mark.parametrize("name", DEMOS)
def test_demo_transcript_states_the_facts_the_sample_questions_expect(name):
    """Each sample question's expected answer must be literally present in a transcript turn."""
    _, _, facts = DEMOS[name]
    spoken = " ".join(turn["text"] for turn in load(name))
    missing = [fact for fact in facts if fact not in spoken]
    assert missing == []
