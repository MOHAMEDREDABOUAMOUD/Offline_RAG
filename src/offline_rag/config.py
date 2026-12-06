"""Central settings loaded from the environment and an optional .env file.

Precedence, highest first:
1. real environment variables
2. values in the .env file
3. defaults defined in Settings

Every tunable value lives here so experiments only need a .env change.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from functools import lru_cache
from pathlib import Path
from typing import Any

DEFAULT_ENV_FILE = Path(".env")

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


class ConfigError(ValueError):
    """Raised when a setting is missing a valid value."""


@dataclass(frozen=True, slots=True)
class Settings:
    # Paths
    docs_dir: Path = Path("data/sample_docs")
    chroma_dir: Path = Path("storage/chroma")
    collection_name: str = "documents"

    # Embedding model, always loaded from a local folder
    embedding_model_path: Path = Path("models/embedding")
    embedding_model_revision: str | None = None

    # Chunking
    chunk_size_words: int = 150
    chunk_overlap_words: int = 30

    # Retrieval
    top_k: int = 3

    # LLM served by Ollama. The base URL has no /v1 suffix because the
    # native API is the one that accepts the "think" option.
    llm_base_url: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen3.5:4b"
    llm_fallback_model: str | None = None
    llm_temperature: float = 0.1
    llm_num_ctx: int = 4096
    llm_timeout: float = 120.0
    llm_think: bool = False

    def __post_init__(self) -> None:
        if self.chunk_size_words <= 0:
            raise ConfigError("CHUNK_SIZE_WORDS must be greater than 0")
        if not 0 <= self.chunk_overlap_words < self.chunk_size_words:
            raise ConfigError("CHUNK_OVERLAP_WORDS must be >= 0 and smaller than CHUNK_SIZE_WORDS")
        if self.top_k < 1:
            raise ConfigError("TOP_K must be at least 1")
        if not 0.0 <= self.llm_temperature <= 2.0:
            raise ConfigError("LLM_TEMPERATURE must be between 0 and 2")
        if self.llm_num_ctx < 512:
            raise ConfigError("LLM_NUM_CTX must be at least 512")
        if self.llm_timeout <= 0:
            raise ConfigError("LLM_TIMEOUT must be greater than 0")
        if not self.llm_model:
            raise ConfigError("LLM_MODEL must not be empty")

    def as_dict(self) -> dict[str, Any]:
        """Plain, JSON friendly snapshot. Stored next to evaluation results."""
        out = asdict(self)
        for key, value in out.items():
            if isinstance(value, Path):
                out[key] = str(value)
        return out


def read_env_file(path: Path) -> dict[str, str]:
    """Parse KEY=VALUE lines. Blank lines and # comments are ignored."""
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :]
        key, sep, value = line.partition("=")
        if not sep:
            raise ConfigError(f"{path}:{lineno}: expected KEY=VALUE")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def _convert(name: str, raw: str, target: Any) -> Any:
    text = raw.strip()
    optional = "None" in str(target)
    if optional and text == "":
        return None
    try:
        if target in (bool, "bool"):
            low = text.lower()
            if low in _TRUE:
                return True
            if low in _FALSE:
                return False
            raise ValueError(text)
        if target in (int, "int"):
            return int(text)
        if target in (float, "float"):
            return float(text)
        if target in (Path, "Path"):
            return Path(text)
    except ValueError:
        raise ConfigError(f"{name}: invalid value {raw!r}") from None
    return text


def load_settings(
    environ: Mapping[str, str] | None = None,
    env_file: Path | str | None = DEFAULT_ENV_FILE,
) -> Settings:
    """Build Settings from defaults, the .env file and the environment."""
    merged: dict[str, str] = {}
    if env_file is not None:
        merged.update(read_env_file(Path(env_file)))
    merged.update(os.environ if environ is None else environ)

    kwargs: dict[str, Any] = {}
    for field in fields(Settings):
        env_name = field.name.upper()
        if env_name in merged:
            kwargs[field.name] = _convert(env_name, merged[env_name], field.type)
    return Settings(**kwargs)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Settings for the running app, read once per process."""
    return load_settings()
