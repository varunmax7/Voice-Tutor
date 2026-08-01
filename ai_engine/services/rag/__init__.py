"""RAG workstream package.

Public surface for consumers (README §2.5 + Phase 9.1):

    from ai_engine.services.rag import get_rag_service
    result = await (await get_rag_service()).resolve(session_id, query)

Rishanth's ``core/conversation.py`` should need exactly one import and one
``await``. Everything else — router, embedder, vector store, reranker — is
wired here from config so callers never touch the internals directly.
"""

from __future__ import annotations

import threading

from ai_engine.services.rag.contracts import (
    Citation,
    ClientContext,
    IVectorStore,
    PROMPT_VAR_KEYS,
    RAGService,
    RetrievalResult,
    Route,
    RouteDecision,
    ScoredChunk,
)

_service: "DefaultRagEngine | None" = None  # noqa: F821 — forward ref
_lock = threading.Lock()


def get_rag_service():
    """Process-wide ``RAGService`` singleton, constructed on first use.

    All heavy imports (embedder, chroma, reranker, router) are deferred to
    this call so contract-only consumers can ``import ai_engine.services.rag``
    without pulling in onnxruntime.
    """
    global _service
    if _service is not None:
        return _service
    with _lock:
        if _service is None:
            _service = _build_service()
    return _service


def reset_rag_service_for_tests(instance=None) -> None:
    """Test-only hook. Never call from production code."""
    global _service
    _service = instance


def _build_service():
    # Local imports keep the RAG-heavy dep tree lazy.
    from ai_engine.config import get_settings
    from ai_engine.core.context_engine import get_engine
    from ai_engine.services.rag.centroids import CentroidStore
    from ai_engine.services.rag.embedder import get_embedder
    from ai_engine.services.rag.rag_engine import DefaultRagEngine
    from ai_engine.services.rag.reranker import RagReranker
    from ai_engine.services.rag.router import RagRouter
    from ai_engine.services.rag.vector_client import get_vector_store

    settings = get_settings()

    embedder = get_embedder(settings)
    vector_store = get_vector_store(settings)
    reranker = RagReranker(settings)  # hardware detector wires in later

    # Router L3 uses the same embedder + a centroid store keyed off namespaces.
    centroid_path = _centroid_path_from_settings(settings)
    centroid_store = CentroidStore(centroid_path)

    class _EmbedderAdapter:
        """Wraps the ONNX embedder in the router's ``QueryEmbedder`` protocol.

        The router calls ``encode_query(str) -> list[float]``; the embedder
        returns np.ndarray. Cheap adapter avoids leaking numpy across the
        Protocol boundary.
        """

        def encode_query(self, query: str) -> list[float]:
            return embedder.encode_query(query).tolist()

    from ai_engine.services.rag.router_l2 import try_load as _try_load_l2

    fasttext_predictor = _try_load_l2(settings.router.fasttext_model)

    router = RagRouter(
        settings,
        fasttext=fasttext_predictor,
        centroid=centroid_store,
        embedder=_EmbedderAdapter(),
    )

    return DefaultRagEngine(
        settings,
        context_engine=get_engine(),
        router=router,
        embedder=embedder,
        vector_store=vector_store,
        reranker=reranker,
    )


def _centroid_path_from_settings(settings) -> str:
    """Centroids live next to the router.ftz path per README §1.1 tree."""
    from pathlib import Path

    return str(Path(settings.router.fasttext_model).parent / "centroids.npz")


__all__ = [
    "Citation",
    "ClientContext",
    "IVectorStore",
    "PROMPT_VAR_KEYS",
    "RAGService",
    "RetrievalResult",
    "Route",
    "RouteDecision",
    "ScoredChunk",
    "get_rag_service",
    "reset_rag_service_for_tests",
]
