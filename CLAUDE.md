# CLAUDE.md — qanalyse

## Project Purpose

`qanalyse` analyses a personal archive of Quora answers exported as a markdown file (`answers.md`).
It provides two capabilities:

1. **Topic modeling** — discover recurring themes across hundreds of answers using BERTopic.
2. **RAG query** — ask natural-language questions and receive answers synthesised from the most
   relevant Q&A pairs using a local Ollama LLM or any OpenAI-compatible API endpoint.

## Architecture Overview

```
answers.md
    │
    ▼
parser.py          → list[QAPair]
    │
    ▼
embedder.py        → NDArray[float32]  (cached to answers.embeddings.npy)
    │
    ├──► topics.py → BERTopic model → rich Table output
    │
    └──► query.py  → cosine similarity → top-k context → ollama.chat() or openai client → answer string
```

All entry points are wired together in `cli.py` via Click commands.

## Key Development Commands

```bash
# Install all dependencies including dev extras
uv sync --extra dev

# Run tests
uv run pytest

# Run tests with coverage
uv run pytest --cov=qanalyse --cov-report=term-missing

# Type check (strict)
uv run mypy qanalyse tests

# Lint
uv run pylint qanalyse tests

# Run topic analysis
uv run qanalyse topics

# Run topic analysis with custom settings
uv run qanalyse topics --answers /path/to/answers.md --top-n 30 --min-topic-size 5

# Ask a question via RAG
uv run qanalyse query "What do you think about machine learning?"

# Use a different Ollama model
uv run qanalyse query "What is your view on open source?" --model llama3.1:8b

# Show the full prompt sent to the LLM
uv run qanalyse query "What are my themes?" --show-prompt

# Use an OpenAI-compatible API (e.g. Groq)
export OPENAI_BASE_URL=https://api.groq.com/openai/v1
export OPENAI_API_KEY=gsk_...
uv run qanalyse query "What is your view on open source?" --openai --model llama-3.1-8b-instant

# Use OpenRouter
export OPENAI_BASE_URL=https://openrouter.ai/api/v1
export OPENAI_API_KEY=sk-or-...
uv run qanalyse query "What is your view on open source?" --openai --model anthropic/claude-3-haiku

# Delete embedding cache to force re-embedding
rm answers.embeddings.npy
```

## File Descriptions

| File | Purpose |
|------|---------|
| `qanalyse/__init__.py` | Package marker and docstring |
| `qanalyse/device.py` | Detect Apple Silicon MPS or fall back to CPU; print to console |
| `qanalyse/parser.py` | Parse `answers.md` into `list[QAPair]` using regex |
| `qanalyse/embedder.py` | Embed text with SentenceTransformer; cache/load `.npy` file |
| `qanalyse/topics.py` | Fit BERTopic and render results as a rich table |
| `qanalyse/query.py` | Cosine-similarity retrieval; Ollama and OpenAI-compatible LLM backends |
| `qanalyse/cli.py` | Click CLI wiring `topics` and `query` commands |
| `tests/test_parser.py` | Unit tests for markdown parsing |
| `tests/test_device.py` | Unit tests for device detection with mocking |
| `tests/test_query.py` | Unit tests for OpenAI-compatible query backend |

## Design Decisions

### Why BERTopic?
BERTopic produces coherent, human-readable topics without requiring a fixed number of clusters in
advance. Its UMAP + HDBSCAN pipeline handles the large variance typical in personal Q&A archives
and works well with pre-computed sentence embeddings, making repeated analysis fast once embeddings
are cached.

### Why sentence-transformers?
`all-MiniLM-L6-v2` is small (22 M parameters), fast, and produces high-quality semantic embeddings
suitable for both topic clustering and similarity retrieval. It runs well on CPU and is dramatically
faster on MPS.

### Why Ollama?
Ollama provides a local, privacy-preserving LLM runtime with a simple Python API. No API keys, no
data leaving the machine. The default `llama3.2:3b` is fast enough for interactive use; `llama3.1:8b`
gives notably better answer quality when latency is acceptable.

### OpenAI-Compatible API support
The `--openai` flag on the `query` command switches the LLM backend from Ollama to any
OpenAI-compatible REST API (Groq, OpenRouter, Together AI, a remote Ollama `/v1` endpoint, etc.).
The endpoint URL and API key are read from `OPENAI_BASE_URL` and `OPENAI_API_KEY` environment
variables. The `--model` flag specifies the provider-specific model name. The retrieval logic
(`_build_prompt`, `find_similar_indices`) is shared between both backends.

### MPS Acceleration
On Apple Silicon, PyTorch's Metal Performance Shaders (MPS) backend accelerates embedding
generation by 3–5x compared to CPU. Device selection happens at startup and is printed clearly so
you always know what is being used.

### Embedding Caching
Embedding a full archive (hundreds of answers) takes 10–60 seconds depending on hardware. The
`.embeddings.npy` cache file is written alongside `answers.md` after the first run; subsequent
`query` or `topics` invocations load it instantly. Delete the file to force re-embedding (e.g.,
after updating `answers.md`).

## Ollama Model Recommendations

| Model | Size | Use case |
|-------|------|----------|
| `llama3.2:3b` | ~2 GB | Fast, good for quick lookups and testing |
| `llama3.1:8b` | ~5 GB | Better reasoning, recommended for quality answers |
| `mistral:7b` | ~4 GB | Good alternative to llama3.1:8b |

Pull a model before first use: `ollama pull llama3.2:3b`
