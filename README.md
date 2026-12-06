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
- **Qwen2.5 1.5B** – Language model for answer generation.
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

## Development

Requirements: Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env

offline-rag --help
ruff check . && ruff format --check .
pytest
```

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
