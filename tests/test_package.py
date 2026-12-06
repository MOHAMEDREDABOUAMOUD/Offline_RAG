import importlib

import pytest

MODULES = [
    "offline_rag",
    "offline_rag.config",
    "offline_rag.schemas",
    "offline_rag.cli",
    "offline_rag.ingest.loaders",
    "offline_rag.ingest.chunking",
    "offline_rag.index.embedder",
    "offline_rag.index.vector_store",
    "offline_rag.query.retriever",
    "offline_rag.query.prompts",
    "offline_rag.query.llm_client",
    "offline_rag.query.pipeline",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(name)
