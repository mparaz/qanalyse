"""Command-line interface for qanalyse."""
from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console

from qanalyse.device import get_device
from qanalyse.embedder import embed_texts, get_cache_path, load_or_create_embeddings
from qanalyse.parser import parse_answers
from qanalyse.query import query_knowledge_base
from qanalyse.topics import analyze_topics, display_topics

console = Console()


@click.group()
def main() -> None:
    """Analyse Quora answers using topic modeling and RAG."""


@main.command()
@click.option(
    "--answers",
    default="answers.md",
    type=click.Path(exists=True, path_type=Path),
    help="Path to the answers markdown file.",
    show_default=True,
)
@click.option(
    "--top-n",
    default=20,
    show_default=True,
    help="Number of top topics to display.",
)
@click.option(
    "--min-topic-size",
    default=10,
    show_default=True,
    help="Minimum number of documents to form a topic.",
)
def topics(answers: Path, top_n: int, min_topic_size: int) -> None:
    """Run BERTopic topic modeling on the Quora answers file."""
    device = get_device()
    pairs = parse_answers(answers)
    console.print(f"[green]Parsed {len(pairs)} Q&A pairs.[/green]")

    docs = [p.as_document() for p in pairs]
    cache_path = get_cache_path(answers)
    embeddings = load_or_create_embeddings(docs, device, cache_path)

    model = analyze_topics(docs, embeddings, min_topic_size=min_topic_size)
    display_topics(model, top_n=top_n)


@main.command()
@click.argument("question")
@click.option(
    "--answers",
    default="answers.md",
    type=click.Path(exists=True, path_type=Path),
    help="Path to the answers markdown file.",
    show_default=True,
)
@click.option(
    "--model",
    default="llama3.2:3b",
    show_default=True,
    help="Ollama model name.",
)
@click.option(
    "--top-k",
    default=10,
    show_default=True,
    help="Number of similar Q&A pairs to include as context.",
)
def query(question: str, answers: Path, model: str, top_k: int) -> None:
    """Answer QUESTION using RAG over the Quora knowledge base."""
    device = get_device()
    pairs = parse_answers(answers)
    console.print(f"[green]Parsed {len(pairs)} Q&A pairs.[/green]")

    docs = [p.as_document() for p in pairs]
    cache_path = get_cache_path(answers)
    corpus_embeddings = load_or_create_embeddings(docs, device, cache_path)

    console.print("[cyan]Embedding your question...[/cyan]")
    question_embedding = embed_texts([question], device=device, show_progress=False)

    answer = query_knowledge_base(
        question=question,
        pairs=pairs,
        corpus_embeddings=corpus_embeddings,
        question_embedding=question_embedding[0],
        ollama_model=model,
        top_k=top_k,
    )

    console.print("\n[bold]Answer:[/bold]")
    console.print(answer)
