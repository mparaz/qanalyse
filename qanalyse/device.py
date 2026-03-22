"""Device detection for Apple Silicon MPS or CPU fallback."""
from __future__ import annotations

import torch
from rich.console import Console

console = Console()


def get_device() -> str:
    """Detect and return the best available compute device."""
    if torch.backends.mps.is_available():
        console.print("[bold green]Device: Apple Silicon MPS[/bold green]")
        return "mps"
    console.print("[yellow]Device: CPU (MPS not available)[/yellow]")
    return "cpu"
