# Offline RAG Assistant

## Overview

Offline RAG Assistant is a local AI-powered application that allows users to interact with their documents through natural language questions.

The project uses **Retrieval-Augmented Generation (RAG)** to retrieve relevant information from local documents and generate context-aware answers using a locally running Large Language Model (LLM).

Its main objective is to provide a document-question-answering system that operates locally, without requiring an internet connection during normal use. This also helps keep document content and processing under the user's control.

## How It Works

The application follows a simple RAG pipeline:

1. **Document ingestion:** Load and extract text from PDF, TXT and Markdown files.
2. **Text processing:** Split extracted content into smaller chunks.
3. **Embedding generation:** Convert text chunks into numerical vectors.
4. **Vector storage:** Store embeddings and document metadata in a local vector database.
5. **Information retrieval:** Retrieve the most relevant passages based on the user's question.
6. **Answer generation:** Provide the retrieved context to a local LLM to generate an answer.
7. **Source references:** Display the relevant document passages used to produce the answer.

## Technologies

- **Python** – Core application development.
- **Ollama** – Local LLM execution.
- **Qwen3.5 4B (Q4_K_M)** – Language model for answer generation.
- **Sentence Transformers (all-MiniLM-L6-v2)** – Text embeddings.
- **ChromaDB** – Local vector storage and similarity search.
- **PyPDF** – PDF text extraction.
- **Streamlit** – User interface.
- **Podman** – Application containerization.

## Main Features

- Local document ingestion and processing.
- Semantic search across document collections.
- AI-powered question answering.
- Answers grounded in retrieved document content.
- Source passage and document references.
- Persistent local vector database.
- Offline operation after initial model and dependency downloads.

## Project Goal

Build a lightweight, reproducible and privacy-conscious AI assistant that makes information stored in local documents easier to access through natural language interactions.

## Installation

Tested on Ubuntu with Python 3.12, 8 GB RAM, CPU only. Run these steps once while online.
Afterwards the app works without internet.

### 1. Python dependencies

The project uses [uv](https://docs.astral.sh/uv/) and a committed `uv.lock`, so every machine
gets the same versions. PyTorch is installed from the CPU-only index (no CUDA download).

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # if uv is not installed
uv sync --locked                                   # creates .venv with exact versions
source .venv/bin/activate
cp .env.example .env
```

### 2. Embedding model (MiniLM)

```bash
hf download sentence-transformers/all-MiniLM-L6-v2 \
  --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 \
  --include "*.json" "*.txt" "model.safetensors" "1_Pooling/*" \
  --local-dir models/embedding
```

### 3. Ollama and Qwen3.5 4B

Install Ollama with the [official Linux guide](https://ollama.com/download/linux), then register the model:

```bash
hf download bartowski/Qwen_Qwen3.5-4B-GGUF Qwen_Qwen3.5-4B-Q4_K_M.gguf \
  --revision 4168f45a16a1290d65a4ec0fa312ae917a4c15d6 \
  --local-dir models/qwen3.5-4b
ollama create qwen3.5:4b -f deployment/ollama/Modelfile
```

`ollama create` copies the weights into Ollama's own store, so the GGUF in `models/` can be
deleted afterwards. If the imported model misbehaves, use the official build instead:
`ollama pull qwen3.5:4b`.

### 4. Smoke test

```bash
python scripts/smoke_env.py            # embeddings + LLM
python scripts/smoke_env.py --skip-llm # embeddings only
```

### Pinned versions

| Component | Version |
|---|---|
| Python | 3.12 |
| torch | 2.15.0+cpu |
| sentence-transformers | 6.3.0 |
| chromadb | 1.5.9 |
| pypdf | 7.3.0 |
| streamlit | 1.68.0 |
| httpx | 0.29.0 |
| Ollama | 0.40.21 |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 @ `1110a243` |
| LLM | bartowski/Qwen_Qwen3.5-4B-GGUF, Q4_K_M @ `4168f45a`, SHA-256 `13c16f42...a983` |

Full list in `uv.lock`.

## Development

```bash
uv sync --locked
ruff check . && ruff format --check .
pytest
offline-rag --help
```

To add a dependency: `uv add <package>`, then commit both `pyproject.toml` and `uv.lock`.

### Repository layout

```
src/offline_rag/   core package (config, schemas, ingest, index, query, cli)
app/               Streamlit UI
tests/             unit tests
eval/              gold questions and evaluation results
data/sample_docs/  public sample documents
deployment/        Containerfile, compose and OpenShift manifests
docs/              architecture, evaluation and offline proof notes
models/, storage/  local model weights and vector index (git-ignored)
```

### Branches

- `main`: stable releases only
- `dev`: integration branch, all pull requests target `dev`
- `feature/<issue>-<name>`: one branch per issue

CI runs lint, tests and a repository hygiene check (no model weights, secrets or large files) on every push and pull request to `main` and `dev`.
