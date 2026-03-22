# qanalyse

Analyse a personal Quora answer archive using **BERTopic** for topic discovery and **RAG** for
natural-language querying. Supports **Ollama** (local, fully offline) and any **OpenAI-compatible
API** (Groq, OpenRouter, Together AI, etc.) as the LLM backend.

## What It Does

- **`topics`** — clusters your Quora answers into coherent topics using BERTopic (UMAP + HDBSCAN +
  c-TF-IDF), then displays a ranked table of topics with keyword summaries.
- **`query`** — answers a natural-language question by finding the most semantically similar Q&A
  pairs in your archive (cosine similarity over sentence embeddings) and feeding them as context to
  a local Ollama LLM or any OpenAI-compatible API endpoint.

## Prerequisites

- **Python 3.11+**
- **[uv](https://docs.astral.sh/uv/)** — fast Python package/project manager
- **[Ollama](https://ollama.com/)** — local LLM runtime (for the `query` command without `--openai`)

## Installation

```bash
# Clone or navigate to the project directory
cd /Users/mparaz/projects/quora/qanalyse

# Install all dependencies
uv sync

# Install with dev tools (mypy, pylint, pytest)
uv sync --extra dev
```

## Ollama Setup

Install Ollama from https://ollama.com, then pull a model:

```bash
# Recommended — small and fast (~2 GB)
ollama pull llama3.2:3b

# Recommended for quality answers (~5 GB)
ollama pull llama3.1:8b
```

Ollama must be running (`ollama serve`) before using the `query` command.

## Usage

### Topic Analysis

Discover recurring themes across your Quora answers:

```bash
# Use default answers.md in the current directory
uv run qanalyse topics

# Custom file and settings
uv run qanalyse topics --answers /path/to/answers.md --top-n 30 --min-topic-size 5
```

**Options:**

| Option | Default | Description |
|--------|---------|-------------|
| `--answers` | `answers.md` | Path to the answers markdown file |
| `--top-n` | `20` | Number of top topics to display |
| `--min-topic-size` | `10` | Minimum documents per topic |

### RAG Query

Ask a question answered from your personal knowledge base:

```bash
# Basic query
uv run qanalyse query "What are your thoughts on machine learning?"

# Use a higher-quality model
uv run qanalyse query "What makes a good software engineer?" --model llama3.1:8b

# Include more context documents
uv run qanalyse query "Tell me about living in Asia" --top-k 15

# Show the full prompt sent to the LLM
uv run qanalyse query "What are my themes?" --show-prompt
```

**Options:**

| Option | Default | Description |
|--------|---------|-------------|
| `--answers` | `answers.md` | Path to the answers markdown file |
| `--model` | `llama3.2:3b` | Model name (Ollama model, or provider-specific when `--openai` is set) |
| `--top-k` | `10` | Number of similar Q&A pairs used as context |
| `--openai` | off | Use an OpenAI-compatible API instead of Ollama |
| `--show-prompt` | off | Print the full prompt sent to the LLM before querying |

### OpenAI-Compatible API

Pass `--openai` to use any OpenAI-compatible endpoint. Set the required environment variables first:

```bash
export OPENAI_BASE_URL=https://api.groq.com/openai/v1   # or any compatible URL
export OPENAI_API_KEY=your_key_here

# Groq (fast inference)
uv run qanalyse query "What are my themes?" --openai --model llama-3.1-8b-instant

# OpenRouter (access to many models)
export OPENAI_BASE_URL=https://openrouter.ai/api/v1
uv run qanalyse query "What are my themes?" --openai --model anthropic/claude-3-haiku
```

Both `OPENAI_BASE_URL` and `OPENAI_API_KEY` must be set; a clear error is shown if either is missing.

## How It Works

```
answers.md  ──parse──►  list[QAPair]  ──embed──►  NDArray[float32]
                                                        │
                              ┌─────────────────────────┤
                              │                         │
                         topics cmd                query cmd
                              │                         │
                         BERTopic fit           cosine similarity
                              │                         │
                         rich table           top-k Q&A context
                                                        │
                                                 ollama.chat()
                                                        │
                                               answer printed
```

1. **Parse** — `answers.md` is split on `---` delimiters and each block is parsed for `**Q:**` /
   `**A:**` markers.
2. **Embed** — Documents are encoded with `all-MiniLM-L6-v2` (SentenceTransformers). On Apple
   Silicon this uses MPS for acceleration.
3. **Topics** — BERTopic reduces embeddings with UMAP, clusters with HDBSCAN, and extracts
   keywords with c-TF-IDF.
4. **Query** — The question is embedded and compared against the corpus via cosine similarity; the
   top-k most relevant Q&A pairs are sent as context to the LLM (Ollama or OpenAI-compatible).

## Embedding Cache

After the first run, embeddings are saved to `answers.embeddings.npy` alongside `answers.md`.
Subsequent runs load this file instantly, making the `query` command fast for interactive use.

To force re-embedding (e.g., after adding new answers):

```bash
rm answers.embeddings.npy
```

## Environment

Tested on **macOS with Apple Silicon M3 Max**. MPS acceleration is used automatically when
available; CPU fallback is used otherwise. The selected device is printed at startup.

## License

MIT — see [LICENSE](LICENSE).

## Development

```bash
uv run pytest                          # run tests
uv run pytest --cov=qanalyse          # with coverage
uv run mypy qanalyse tests            # type check
uv run pylint qanalyse tests          # lint
```
