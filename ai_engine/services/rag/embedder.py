"""ONNX int8 multilingual embedder (README Phase 3, EDDS Ch. 13 support).

Loads ``multilingual-e5-small`` (int8-quantized) via ``onnxruntime`` and
tokenizes with the Rust ``tokenizers`` crate. **No ``transformers`` runtime
dependency** (README §6 anti-patterns): the fast tokenizer.json is
self-contained.

Two encoding entry points:
  * ``encode_query(str) -> np.ndarray``    — shape (dim,), applies ``query: ``
  * ``encode_passages(list[str]) -> np.ndarray`` — shape (n, dim), applies ``passage: ``

The E5 prefixes are **not optional** — omitting them silently degrades recall
(README Phase 3.3). Vectors are L2-normalized so cosine similarity collapses
to a plain dot product, matching what Chroma computes with ``hnsw:space=cosine``.

Lazy singleton via ``get_embedder()`` + a ``warmup()`` running one dummy
encode. First ONNX inference is 5–10× slower than steady state; that penalty
must not land on a real student's turn (README Phase 3.6).
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Iterable

import numpy as np

from ai_engine.config import RagSettings, get_settings

log = logging.getLogger(__name__)


class EmbedderError(RuntimeError):
    """Raised for missing model/tokenizer files or unrecoverable inference errors."""


class ONNXEmbedder:
    """CPU ONNX embedder for multilingual-e5-small (or a compatible model).

    Not thread-safe internally — ``onnxruntime.InferenceSession`` is, but the
    tokenizer batch call isn't guaranteed to be. Caller either uses the
    lazy singleton (which is created under a lock) or serializes access.
    """

    def __init__(self, settings: RagSettings) -> None:
        # Local imports so the module is importable in environments that
        # haven't run ``pip install .`` yet (e.g. contract-only consumers).
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as e:  # pragma: no cover — dep is declared
            raise EmbedderError(f"embedder runtime deps not installed: {e}") from e

        model_path = Path(settings.embedder.model_path).resolve()
        tokenizer_dir = Path(settings.embedder.tokenizer_path).resolve()
        tokenizer_json = tokenizer_dir / "tokenizer.json"

        if not model_path.is_file():
            raise EmbedderError(
                f"embedder model file not found at {model_path}. "
                'Run `python -m ai_engine.services.rag.ingest.download_embedder`.'
            )
        if not tokenizer_json.is_file():
            raise EmbedderError(
                f"tokenizer.json not found at {tokenizer_json}. "
                'Run `python -m ai_engine.services.rag.ingest.download_embedder`.'
            )

        so = ort.SessionOptions()
        so.intra_op_num_threads = settings.embedder.intra_op_num_threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
        # Model input names vary by export; discover them once.
        input_names = {i.name for i in self._session.get_inputs()}
        self._needs_token_type_ids = "token_type_ids" in input_names
        self._input_names = input_names

        self._tokenizer = Tokenizer.from_file(str(tokenizer_json))
        # Truncate at max_seq_len so long passages don't OOM the session.
        # E5 was trained at 512; config caps at 256 to hold latency on N100.
        self._tokenizer.enable_truncation(max_length=settings.embedder.max_seq_len)
        # Pad within each batch so we can stack into a single ndarray.
        self._tokenizer.enable_padding(pad_id=1, pad_token="<pad>")  # XLM-R pad id

        self._dim = settings.embedder.dim
        self._max_len = settings.embedder.max_seq_len
        self._q_prefix = settings.embedder.query_prefix
        self._p_prefix = settings.embedder.passage_prefix
        self._warmed = False

    # ------------------------------------------------------------------ public

    @property
    def dim(self) -> int:
        return self._dim

    def encode_query(self, query: str) -> np.ndarray:
        """Encode one query. Returns a 1-D float32 vector of length ``dim``."""
        if not isinstance(query, str):
            raise EmbedderError(f"encode_query expects str, got {type(query).__name__}")
        vecs = self._encode_batch([self._q_prefix + query])
        return vecs[0]

    def encode_passages(
        self,
        passages: list[str] | Iterable[str],
        *,
        batch_size: int = 16,
    ) -> np.ndarray:
        """Encode many passages. Returns a 2-D float32 array of shape (n, dim)."""
        texts = [self._p_prefix + p for p in passages]
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)

        chunks: list[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            chunks.append(self._encode_batch(texts[i : i + batch_size]))
        return np.concatenate(chunks, axis=0)

    def warmup(self) -> None:
        """Run one dummy encode to page weights into caches (README Phase 3.6)."""
        if self._warmed:
            return
        _ = self.encode_query("warmup")
        self._warmed = True
        log.info("embedder warmed (dim=%d, max_seq_len=%d)", self._dim, self._max_len)

    # ------------------------------------------------------------------ internal

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        encs = self._tokenizer.encode_batch(texts)
        input_ids = np.array([e.ids for e in encs], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)

        feed: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if self._needs_token_type_ids:
            feed["token_type_ids"] = np.zeros_like(input_ids)

        # Filter to the model's declared inputs — some exports skip one.
        feed = {k: v for k, v in feed.items() if k in self._input_names}

        outputs = self._session.run(None, feed)
        last_hidden = outputs[0]  # (batch, seq, hidden)

        pooled = _mean_pool(last_hidden, attention_mask)
        return _l2_normalize(pooled).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Numerics
# ---------------------------------------------------------------------------


def _mean_pool(last_hidden: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    """Mean over sequence positions, weighted by the attention mask.

    Padding tokens must not contribute — otherwise short queries in a padded
    batch would drift toward the pad-token embedding.
    """
    mask = attention_mask.astype(np.float32)[:, :, None]  # (b, s, 1)
    summed = (last_hidden * mask).sum(axis=1)             # (b, hidden)
    counts = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
    return summed / counts


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(norms, a_min=1e-12, a_max=None)


# ---------------------------------------------------------------------------
# Lazy singleton
# ---------------------------------------------------------------------------


_singleton: ONNXEmbedder | None = None
_singleton_lock = threading.Lock()


def get_embedder(settings: RagSettings | None = None) -> ONNXEmbedder:
    """Process-wide embedder. First call constructs; subsequent calls reuse."""
    global _singleton
    if _singleton is not None:
        return _singleton
    with _singleton_lock:
        if _singleton is None:
            _singleton = ONNXEmbedder(settings or get_settings())
    return _singleton


def reset_embedder_for_tests(instance: ONNXEmbedder | None = None) -> None:
    """Test hook. Never call from production code."""
    global _singleton
    _singleton = instance


__all__ = [
    "EmbedderError",
    "ONNXEmbedder",
    "get_embedder",
    "reset_embedder_for_tests",
]
