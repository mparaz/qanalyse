"""BERTopic-based topic analysis and display utilities."""
from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from bertopic import BERTopic
from rich.console import Console
from rich.table import Table

console = Console()


def analyze_topics(
    docs: list[str],
    embeddings: npt.NDArray[np.float32],
    min_topic_size: int = 10,
) -> Any:
    """Fit a BERTopic model to the provided documents and pre-computed embeddings.

    Args:
        docs: List of document strings to model topics from.
        embeddings: Pre-computed embeddings array of shape (len(docs), dim).
        min_topic_size: Minimum number of documents required to form a topic.

    Returns:
        A fitted BERTopic model instance.
    """
    console.print("[cyan]Fitting BERTopic model...[/cyan]")
    model = BERTopic(min_topic_size=min_topic_size, calculate_probabilities=False)
    model.fit_transform(docs, embeddings)
    return model


def display_topics(model: Any, top_n: int = 20) -> None:
    """Display the top topics from a fitted BERTopic model using a rich Table.

    Outlier topic -1 is excluded from the main table; its document count is
    shown separately below the table.

    Args:
        model: A fitted BERTopic model instance.
        top_n: Maximum number of topics to display in the table.
    """
    topic_info: list[dict[str, Any]] = model.get_topic_info().to_dict("records")

    table = Table(title=f"Top {top_n} Topics", show_header=True, header_style="bold magenta")
    table.add_column("Topic ID", style="cyan", justify="right")
    table.add_column("Count", style="green", justify="right")
    table.add_column("Keywords", style="white")

    outlier_count = 0
    displayed = 0

    for row in topic_info:
        topic_id = int(row["Topic"])
        count = int(row["Count"])

        if topic_id == -1:
            outlier_count = count
            continue

        if displayed >= top_n:
            continue

        # Keywords are stored as a list of (word, score) tuples via get_topic()
        topic_words = model.get_topic(topic_id)
        if topic_words:
            keywords = ", ".join(word for word, _ in topic_words[:8])
        else:
            keywords = str(row.get("Name", ""))

        table.add_row(str(topic_id), str(count), keywords)
        displayed += 1

    console.print(table)
    if outlier_count:
        console.print(
            f"[dim]Outlier documents (topic -1): {outlier_count}[/dim]"
        )
