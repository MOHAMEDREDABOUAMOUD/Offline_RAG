import json
from pathlib import Path

import pytest

from offline_rag.config import ConfigError, Settings, load_settings, read_env_file

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_defaults_without_env_or_file():
    s = load_settings(environ={}, env_file=None)
    assert s == Settings()
    assert s.llm_model == "qwen3.5:4b"
    assert s.chunk_size_words == 150
    assert s.chunk_overlap_words == 30
    assert s.top_k == 3
    assert s.llm_think is False
    assert s.embedding_model_revision is None


def test_environment_overrides_defaults():
    s = load_settings(
        environ={
            "TOP_K": "5",
            "LLM_MODEL": "qwen2.5:1.5b",
            "LLM_THINK": "true",
            "LLM_TEMPERATURE": "0.3",
            "CHROMA_DIR": "/tmp/chroma",
        },
        env_file=None,
    )
    assert s.top_k == 5
    assert s.llm_model == "qwen2.5:1.5b"
    assert s.llm_think is True
    assert s.llm_temperature == 0.3
    assert s.chroma_dir == Path("/tmp/chroma")


def test_env_file_is_read(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        '# comment\n\nCHUNK_SIZE_WORDS=200\nexport TOP_K=4\nLLM_MODEL="qwen3.5:2b"\n',
        encoding="utf-8",
    )
    s = load_settings(environ={}, env_file=env)
    assert s.chunk_size_words == 200
    assert s.top_k == 4
    assert s.llm_model == "qwen3.5:2b"


def test_environment_wins_over_env_file(tmp_path):
    env = tmp_path / ".env"
    env.write_text("TOP_K=4\n", encoding="utf-8")
    assert load_settings(environ={"TOP_K": "7"}, env_file=env).top_k == 7


def test_missing_env_file_is_fine(tmp_path):
    assert load_settings(environ={}, env_file=tmp_path / "nope.env") == Settings()


def test_empty_optional_values_become_none():
    s = load_settings(
        environ={"LLM_FALLBACK_MODEL": "", "EMBEDDING_MODEL_REVISION": " "}, env_file=None
    )
    assert s.llm_fallback_model is None
    assert s.embedding_model_revision is None


def test_unknown_keys_are_ignored():
    s = load_settings(environ={"PATH": "/usr/bin", "HF_HUB_OFFLINE": "1"}, env_file=None)
    assert s == Settings()


@pytest.mark.parametrize(
    "env",
    [
        {"TOP_K": "three"},
        {"LLM_THINK": "maybe"},
        {"TOP_K": "0"},
        {"CHUNK_SIZE_WORDS": "100", "CHUNK_OVERLAP_WORDS": "100"},
        {"CHUNK_OVERLAP_WORDS": "-1"},
        {"LLM_TEMPERATURE": "3"},
        {"LLM_NUM_CTX": "128"},
        {"LLM_TIMEOUT": "0"},
        {"LLM_MODEL": ""},
    ],
)
def test_invalid_values_raise(env):
    with pytest.raises(ConfigError):
        load_settings(environ=env, env_file=None)


def test_bad_env_file_line_raises(tmp_path):
    env = tmp_path / ".env"
    env.write_text("JUSTAKEY\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="KEY=VALUE"):
        read_env_file(env)


def test_as_dict_is_json_serializable():
    snapshot = Settings().as_dict()
    assert snapshot["docs_dir"] == "data/sample_docs"
    assert snapshot["llm_model"] == "qwen3.5:4b"
    json.dumps(snapshot)


def test_env_example_matches_settings():
    """Every Settings field must be documented in .env.example and vice versa."""
    example = read_env_file(REPO_ROOT / ".env.example")
    field_names = {name.upper() for name in Settings().as_dict()}
    library_flags = {"HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "ANONYMIZED_TELEMETRY"}
    assert set(example) - library_flags == field_names


def test_env_example_loads_cleanly():
    s = load_settings(environ={}, env_file=REPO_ROOT / ".env.example")
    assert s == Settings()
