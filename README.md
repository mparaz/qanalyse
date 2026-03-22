# qanalyse

Analyse a personal Quora answer archive using **BERTopic** for topic discovery and **Ollama** for
retrieval-augmented generation (RAG). Runs locally, no cloud APIs required.

## What It Does

- **`topics`** — clusters your Quora answers into coherent topics using BERTopic (UMAP + HDBSCAN +
  c-TF-IDF), then displays a ranked table of topics with keyword summaries.
- **`query`** — answers a natural-language question by finding the most semantically similar Q&A
  pairs in your archive (cosine similarity over sentence embeddings) and feeding them as context to
  a local Ollama LLM.

## Prerequisites

- **Python 3.11+**
- **[uv](https://docs.astral.sh/uv/)** — fast Python package/project manager
- **[Ollama](https://ollama.com/)** — local LLM runtime (for the `query` command)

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
```

**Options:**

| Option | Default | Description |
|--------|---------|-------------|
| `--answers` | `answers.md` | Path to the answers markdown file |
| `--model` | `llama3.2:3b` | Ollama model name |
| `--top-k` | `10` | Number of similar Q&A pairs used as context |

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
   top-k most relevant Q&A pairs are sent as context to the Ollama LLM.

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

## Development

```bash
uv run pytest                          # run tests
uv run pytest --cov=qanalyse          # with coverage
uv run mypy qanalyse tests            # type check
uv run pylint qanalyse tests          # lint
```
