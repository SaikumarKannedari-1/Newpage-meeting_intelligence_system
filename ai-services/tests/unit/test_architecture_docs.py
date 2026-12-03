"""Keep the architecture diagrams in the root README identical to docs/architecture.md."""

import re
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[2]
ARCHITECTURE_DOC = BACKEND_ROOT / "docs" / "architecture.md"
ROOT_README = BACKEND_ROOT.parent / "README.md"
DIAGRAM = re.compile(r"```mermaid\n(.*?)```", re.DOTALL)


def diagrams(path: Path) -> list[str]:
    """Return every Mermaid block in a Markdown file, in order."""
    return DIAGRAM.findall(path.read_text(encoding="utf-8"))


def test_root_readme_shows_the_same_diagrams_as_the_architecture_doc():
    """The README copy must not drift: edit the doc, then regenerate the README section."""
    if not ROOT_README.exists():
        pytest.skip("the backend is checked out without the repository root README")
    expected = diagrams(ARCHITECTURE_DOC)
    assert len(expected) == 3  # system overview, asking a question, uploading a transcript
    assert diagrams(ROOT_README) == expected


def test_diagram_labels_do_not_start_like_a_markdown_list():
    """A label such as "1. Parse" renders as 'Unsupported markdown: list' in some Mermaid versions."""
    labels = re.findall(r'"(\d+\.\s[^"]*)"', "\n".join(diagrams(ARCHITECTURE_DOC)))
    assert labels == []
