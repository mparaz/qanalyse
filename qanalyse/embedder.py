"""Text embedding utilities with caching support."""
from __future__ import annotations

from pathlib import Path

from typing import cast

import numpy as np
import numpy.typing as npt
from rich.console import Console
from sentence_transformers import SentenceTransformer

console = Console()


def embed_texts(
    texts: list[str],
    device: str,
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 64,
    show_progress: bool = True,
) -> npt.NDArray[np.float32]:
    """Embed a list of texts using a SentenceTransformer model.

    Args:
        texts: List of text strings to embed.
        device: Compute device to use ('mps' or 'cpu').
        model_name: Name of the SentenceTransformer model to use.
        batch_size: Number of texts to encode per batch.
        show_progress: Whether to display a progress bar during encoding.

    Returns:
        A 2D NumPy array of shape (len(texts), embedding_dim) with float32 dtype.
    """
    console.print(f"[cyan]Loading embedding model: {model_name}[/cyan]")
    model = SentenceTransformer(model_name, device=device)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
    )
    return np.array(embeddings, dtype=np.float32)


def get_cache_path(answers_path: Path) -> Path:
    """Return the path where embeddings will be cached alongside the answers file.

    Args:
        answers_path: Path to the answers markdown file.

    Returns:
        Path with the '.embeddings.npy' suffix replacing the original suffix.
    """
    return answers_path.with_suffix(".embeddings.npy")


def load_or_create_embeddings(
    docs: list[str],
    device: str,
    cache_path: Path,
) -> npt.NDArray[np.float32]:
    """Load embeddings from cache if available, otherwise create and cache them.

    Args:
        docs: List of document strings to embed if cache is missing.
        device: Compute device to use for embedding if cache is missing.
        cache_path: Path to the '.npy' cache file.

    Returns:
        A 2D NumPy array of embeddings with float32 dtype.
    """
    if cache_path.exists():
        console.print(f"[cyan]Loading cached embeddings from {cache_path}[/cyan]")
        return cast(npt.NDArray[np.float32], np.load(str(cache_path)).astype(np.float32))

    console.print("[cyan]Creating embeddings (this may take a while)...[/cyan]")
    embeddings = embed_texts(docs, device=device)
    np.save(str(cache_path), embeddings)
    console.print(f"[green]Embeddings saved to {cache_path}[/green]")
    return embeddings
