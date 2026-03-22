"""RAG query engine using Ollama for answer generation."""
from __future__ import annotations

import numpy as np
import numpy.typing as npt
import ollama
from rich.console import Console
from sklearn.metrics.pairwise import cosine_similarity

from qanalyse.parser import QAPair

console = Console()


def find_similar_indices(
    question_embedding: npt.NDArray[np.float32],
    corpus_embeddings: npt.NDArray[np.float32],
    top_k: int,
) -> list[int]:
    """Find the indices of the most similar corpus entries for a query embedding.

    Similarity is measured using cosine similarity. Results are returned in
    descending order of similarity score.

    Args:
        question_embedding: 1D or 2D embedding array for the query.
        corpus_embeddings: 2D embedding array for all corpus documents.
        top_k: Number of top results to return.

    Returns:
        A list of integer indices into corpus_embeddings, sorted by descending similarity.
    """
    query_2d = question_embedding.reshape(1, -1)
    similarities: npt.NDArray[np.float64] = cosine_similarity(query_2d, corpus_embeddings)[0]
    top_indices = np.argsort(similarities)[::-1][:top_k]
    return [int(i) for i in top_indices]


def query_knowledge_base(
    question: str,
    pairs: list[QAPair],
    corpus_embeddings: npt.NDArray[np.float32],
    question_embedding: npt.NDArray[np.float32],
    ollama_model: str = "llama3.2:3b",
    top_k: int = 10,
) -> str:
    """Answer a question using RAG over the Quora Q&A knowledge base.

    Retrieves the top-k most relevant Q&A pairs via cosine similarity, then
    sends them as context to an Ollama LLM to generate a synthesised answer.

    Args:
        question: The user's question string.
        pairs: Full list of parsed Q&A pairs forming the knowledge base.
        corpus_embeddings: Pre-computed embeddings for all pairs.
        question_embedding: Embedding of the user's question.
        ollama_model: Name of the Ollama model to use for generation.
        top_k: Number of context Q&A pairs to include in the prompt.

    Returns:
        The model's response as a string, or a descriptive error message on failure.
    """
    indices = find_similar_indices(question_embedding, corpus_embeddings, top_k)

    context_parts: list[str] = []
    for rank, idx in enumerate(indices, start=1):
        pair = pairs[idx]
        context_parts.append(
            f"[Context {rank}]\nQ: {pair.question}\nA: {pair.answer}"
        )
    context = "\n\n".join(context_parts)

    prompt = (
        f"You are a helpful assistant. Use the following Quora Q&A pairs as context "
        f"to answer the question below. If the context does not contain enough "
        f"information, say so.\n\n"
        f"{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )

    console.print(f"[cyan]Querying Ollama model: {ollama_model}[/cyan]")
    console.print(f"[magenta]Querying Ollama model: {prompt}[/magenta]")

    try:
        response = ollama.chat(
            model=ollama_model,
            messages=[{"role": "user", "content": prompt}],
        )
        content: str | None = response.message.content
        return content or "No response"
    except ollama.ResponseError as exc:
        return (
            f"Ollama error: {exc}\n"
            f"Make sure the model '{ollama_model}' is available. "
            f"Run: ollama pull {ollama_model}"
        )
