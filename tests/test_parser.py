"""Tests for the answers.md parser."""
from __future__ import annotations

from pathlib import Path

import pytest

from qanalyse.parser import QAPair, parse_answers


SAMPLE_MD = """\
**Q:** What is Python?

**A:** Python is a high-level programming language.

---

**Q:** What is BERTopic?

**A:** BERTopic is a topic modeling technique that leverages transformers.

---

**Q:** No answer block here

---

Just some random text with no Q or A markers.

---
"""


@pytest.fixture()
def sample_file(tmp_path: Path) -> Path:
    """Write a small sample markdown file and return its path."""
    md_file = tmp_path / "answers.md"
    md_file.write_text(SAMPLE_MD, encoding="utf-8")
    return md_file


def test_parse_basic(sample_file: Path) -> None:
    """Two complete Q&A blocks should be parsed; partial/empty blocks skipped."""
    pairs = parse_answers(sample_file)
    assert len(pairs) == 2
    assert pairs[0].question == "What is Python?"
    assert "high-level" in pairs[0].answer
    assert pairs[1].question == "What is BERTopic?"
    assert "transformers" in pairs[1].answer


def test_parse_skips_empty_blocks(sample_file: Path) -> None:
    """Blocks without both **Q:** and **A:** markers must be skipped."""
    pairs = parse_answers(sample_file)
    # "No answer block here" and the plain text block should both be skipped
    questions = [p.question for p in pairs]
    assert "No answer block here" not in questions


def test_qa_pair_as_document() -> None:
    """as_document() should contain both the question and the answer text."""
    pair = QAPair(question="What is uv?", answer="uv is a fast Python package manager.")
    doc = pair.as_document()
    assert "What is uv?" in doc
    assert "uv is a fast Python package manager." in doc
