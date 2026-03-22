"""Parser for Quora Q&A markdown files."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class QAPair:
    """A single Quora question and answer pair."""

    question: str
    answer: str

    def as_document(self) -> str:
        """Return the Q&A pair as a single document string for embedding."""
        return f"Question: {self.question}\nAnswer: {self.answer}"


def parse_answers(file_path: Path) -> list[QAPair]:
    """Parse a markdown file of Quora answers into a list of QAPair objects.

    The file is expected to contain blocks separated by '---', where each block
    contains a question prefixed with '**Q:**' and an answer prefixed with '**A:**'.

    Args:
        file_path: Path to the markdown answers file.

    Returns:
        A list of QAPair objects with question and answer text stripped of whitespace.
    """
    text = file_path.read_text(encoding="utf-8")
    blocks = re.split(r"\n---\n", text)

    pairs: list[QAPair] = []
    question_pattern = re.compile(r"\*\*Q:\*\*\s*(.+)", re.DOTALL)
    answer_pattern = re.compile(r"\*\*A:\*\*\s*(.+)", re.DOTALL)

    for block in blocks:
        q_match = question_pattern.search(block)
        a_match = answer_pattern.search(block)

        if not q_match or not a_match:
            continue

        # The answer is everything from **A:** to end of block; strip trailing whitespace
        answer_text = a_match.group(1).strip()

        # Extract question text as everything between **Q:** marker and **A:** marker
        a_start = block.find("**A:**")
        question_text = block[q_match.start(1): a_start].strip()

        if question_text and answer_text:
            pairs.append(QAPair(question=question_text, answer=answer_text))

    return pairs
