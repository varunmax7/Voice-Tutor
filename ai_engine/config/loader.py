"""Config loader for the RAG workstream.

README §0.3: no hardcoded values. Every threshold, model name, path, top-k,
and namespace pattern loads from `ai_engine/config/rag.yaml`. This module
validates that YAML into a Pydantic model at import time and fails loudly
on any malformed or missing field (README Phase 1.3 Exit Gate 1).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

# Path to the shipped default config. Overridable via env var so tests and
# alternate deployments can point at a different YAML without monkeypatching.
DEFAULT_CONFIG_PATH = Path(__file__).parent / "rag.yaml"
CONFIG_PATH_ENV = "SRISHTI_RAG_CONFIG"


class ConfigError(RuntimeError):
    """Raised when the RAG config YAML is missing, unreadable, or invalid."""


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ChromaSettings(_StrictModel):
    path: str
    distance: Literal["cosine", "l2", "ip"] = "cosine"


class PineconeSettings(_StrictModel):
    index: str
    enabled: bool = False


class VectorStoreSettings(_StrictModel):
    provider: Literal["chroma", "pinecone"] = "chroma"
    chroma: ChromaSettings
    pinecone: PineconeSettings


class EmbedderSettings(_StrictModel):
    model_path: str
    tokenizer_path: str
    dim: int = Field(gt=0)
    max_seq_len: int = Field(gt=0)
    query_prefix: str
    passage_prefix: str
    intra_op_num_threads: int = Field(gt=0, default=2)


class RetrievalSettings(_StrictModel):
    top_k: int = Field(gt=0)
    top_n: int = Field(gt=0)
    similarity_threshold: float = Field(ge=0.0, le=1.0)
    max_context_chars: int = Field(gt=0)


class RerankSettings(_StrictModel):
    enabled: Literal["auto", "on", "off"] = "auto"
    model_path: str
    bypass_cpu_patterns: list[str]
    bypass_if_cores_lt: int = Field(gt=0)


class RouterSettings(_StrictModel):
    fasttext_model: str
    fasttext_confidence_min: float = Field(ge=0.0, le=1.0)
    centroid_similarity_min: float = Field(ge=0.0, le=1.0)
    min_query_chars: int = Field(ge=0)


class ChunkingSettings(_StrictModel):
    target_tokens: int = Field(gt=0)
    overlap_tokens: int = Field(ge=0)


class NamespaceSettings(_StrictModel):
    pattern: str

    @field_validator("pattern")
    @classmethod
    def _must_have_placeholders(cls, v: str) -> str:
        # Namespace pattern must reference both grade and subject; ContextEngine
        # relies on it (README §2.1 namespace() / §5 quick-reference).
        for token in ("{grade}", "{subject}"):
            if token not in v:
                raise ValueError(f"namespace.pattern missing required placeholder {token!r}")
        return v


class ContextSettings(_StrictModel):
    session_ttl_seconds: int = Field(gt=0)
    purge_interval_seconds: int = Field(gt=0)


class RagSettings(_StrictModel):
    version: str
    vector_store: VectorStoreSettings
    embedder: EmbedderSettings
    retrieval: RetrievalSettings
    rerank: RerankSettings
    router: RouterSettings
    chunking: ChunkingSettings
    namespace: NamespaceSettings
    context: ContextSettings
    timeout_ms: int = Field(gt=0, default=300)


def load_settings(path: str | os.PathLike[str] | None = None) -> RagSettings:
    """Load, parse, and validate the RAG config YAML.

    Precedence: explicit ``path`` arg → ``$SRISHTI_RAG_CONFIG`` env var →
    the shipped default at ``ai_engine/config/rag.yaml``.

    Any I/O, parse, or validation error is re-raised as ``ConfigError`` so
    callers have one exception type to catch. README §0.3: "fail loudly on a
    malformed config; never silently default".
    """
    if path is None:
        path = os.environ.get(CONFIG_PATH_ENV) or DEFAULT_CONFIG_PATH
    cfg_path = Path(path)
    try:
        raw = cfg_path.read_text(encoding="utf-8")
    except OSError as e:
        raise ConfigError(f"cannot read RAG config at {cfg_path}: {e}") from e

    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError as e:
        raise ConfigError(f"RAG config YAML is malformed ({cfg_path}): {e}") from e

    if not isinstance(data, dict):
        raise ConfigError(
            f"RAG config at {cfg_path} must be a mapping at the top level; "
            f"got {type(data).__name__}"
        )

    try:
        return RagSettings.model_validate(data)
    except ValidationError as e:
        raise ConfigError(f"RAG config failed validation ({cfg_path}):\n{e}") from e


@lru_cache(maxsize=1)
def get_settings() -> RagSettings:
    """Process-wide cached settings. Cleared in tests via ``get_settings.cache_clear()``."""
    return load_settings()
