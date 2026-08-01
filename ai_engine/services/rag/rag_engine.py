"""RAG Engine — the single ``RAGService`` implementation (README Phase 8).

Sequence (all guarded by an outer ``try/except`` + whole-call timeout):

  1. ``ctx = await context_engine.get(session_id)``  → derive namespace
  2. ``decision = router.route(query, ctx)``
  3. Non-RAG route → return ``RetrievalResult(fallback=True, route=decision.route)``
     immediately, before any embedding
  4. ``qvec = embedder.encode_query(query)``
  5. ``hits = await vector_store.query(namespace, qvec, top_k)``
  6. ``max_score < similarity_threshold`` → empty context, fallback=True (EDDS §13.3)
  7. ``hits = reranker.rerank(query, hits, top_n)``
  8. Format per README §2.4, truncate to ``max_context_chars`` on chunk boundaries
  9. Build ``Citation`` list from surviving chunks only
 10. Return ``RetrievalResult`` with populated ``stage_timings``

**Non-negotiables (README Phase 8):**
  * ``resolve()`` NEVER raises — every branch returns a ``RetrievalResult``
  * Whole-call timeout from ``settings.timeout_ms``
  * One structured log line per call
  * ``warmup()`` chains embedder + vector_store warmups
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from ai_engine.config.loader import RagSettings
from ai_engine.core.context_engine import ContextEngine
from ai_engine.services.rag.contracts import (
    Citation,
    ClientContext,
    IVectorStore,
    RetrievalResult,
    Route,
    RouteDecision,
    ScoredChunk,
)
from ai_engine.services.rag.reranker import RagReranker
from ai_engine.services.rag.router import RagRouter

log = logging.getLogger(__name__)


class DefaultRagEngine:
    """Wires router + embedder + vector store + reranker into ``RAGService``."""

    def __init__(
        self,
        settings: RagSettings,
        *,
        context_engine: ContextEngine,
        router: RagRouter,
        embedder: Any,           # ONNXEmbedder — Any keeps this file cheap-to-import
        vector_store: IVectorStore,
        reranker: RagReranker,
    ) -> None:
        self._settings = settings
        self._context = context_engine
        self._router = router
        self._embedder = embedder
        self._store = vector_store
        self._reranker = reranker

        self._top_k = settings.retrieval.top_k
        self._top_n = settings.retrieval.top_n
        self._threshold = settings.retrieval.similarity_threshold
        self._max_chars = settings.retrieval.max_context_chars
        self._namespace_pattern = settings.namespace.pattern
        self._timeout_s = settings.timeout_ms / 1000.0

    # ------------------------------------------------------------------ public

    async def resolve(self, session_id: str, query: str) -> RetrievalResult:
        started = time.perf_counter()
        try:
            return await asyncio.wait_for(
                self._resolve_inner(session_id, query, started),
                timeout=self._timeout_s,
            )
        except asyncio.TimeoutError:
            log.warning(
                "rag.resolve timeout session_id=%s query_len=%d timeout_ms=%d",
                session_id, len(query), self._settings.timeout_ms,
            )
            return _fallback_result(Route.DIRECT, "timeout", started)
        except Exception:
            # Never let a failure propagate — the voice loop must not die.
            log.exception("rag.resolve unexpected error session_id=%s", session_id)
            return _fallback_result(Route.DIRECT, "exception", started)

    async def warmup(self) -> None:
        try:
            self._embedder.warmup()
        except Exception:
            log.exception("embedder warmup failed")
        try:
            await self._store.warmup()  # type: ignore[attr-defined]
        except AttributeError:
            pass  # optional protocol method
        except Exception:
            log.exception("vector_store warmup failed")

    async def health(self) -> dict:
        try:
            store_health = await self._store.health()
        except Exception as e:
            store_health = {"error": str(e)}
        return {
            "workstream": "rag",
            "reranker_bypassed": self._reranker.bypassed,
            "timeout_ms": self._settings.timeout_ms,
            "vector_store": store_health,
        }

    # ------------------------------------------------------------------ internal

    async def _resolve_inner(
        self,
        session_id: str,
        query: str,
        started: float,
    ) -> RetrievalResult:
        stage: dict[str, float] = {}

        # --- 1. context lookup ---------------------------------------------
        t0 = time.perf_counter()
        ctx: ClientContext = await self._context.get(session_id)
        stage["context"] = _ms_since(t0)

        # --- 2. route ------------------------------------------------------
        t0 = time.perf_counter()
        decision: RouteDecision = self._router.route(query, ctx)
        stage["route"] = _ms_since(t0)

        # --- 3. non-RAG short-circuit --------------------------------------
        if decision.route is not Route.RAG:
            _log_call(session_id, decision, max_score=0.0, n_cites=0, stage=stage)
            return RetrievalResult(
                context_text="",
                citations=[],
                max_score=0.0,
                fallback=True,
                route=decision.route,
                latency_ms=_ms_since(started),
                stage_timings=stage,
            )

        namespace = decision.namespace or ctx.namespace(self._namespace_pattern)
        # Defensive: the router guarantees a namespace for the RAG route
        # (its L1 forces DIRECT when None). Belt-and-braces for future edits.
        if namespace is None:
            log.warning("rag.resolve RAG route with no namespace — degrading to DIRECT")
            return _fallback_result(Route.DIRECT, "missing_namespace", started, stage)

        # --- 4. embed query ------------------------------------------------
        t0 = time.perf_counter()
        try:
            qvec = self._embedder.encode_query(query)
        except Exception:
            log.exception("rag.resolve embed failed")
            return _fallback_result(Route.RAG, "embed_error", started, stage)
        stage["embed"] = _ms_since(t0)

        # --- 5. vector query ----------------------------------------------
        t0 = time.perf_counter()
        try:
            hits: list[ScoredChunk] = await self._store.query(
                namespace, qvec.tolist(), self._top_k
            )
        except Exception:
            log.exception("rag.resolve vector query failed")
            return _fallback_result(Route.RAG, "vector_query_error", started, stage)
        stage["vector"] = _ms_since(t0)

        max_score = max((h.score for h in hits), default=0.0)

        # --- 6. similarity threshold --------------------------------------
        if not hits or max_score < self._threshold:
            log.warning(
                "rag.resolve threshold_miss session=%s ns=%s max=%.3f min=%.3f",
                session_id, namespace, max_score, self._threshold,
            )
            _log_call(session_id, decision, max_score, 0, stage)
            return RetrievalResult(
                context_text="",
                citations=[],
                max_score=max_score,
                fallback=True,
                route=Route.RAG,
                latency_ms=_ms_since(started),
                stage_timings=stage,
            )

        # --- 7. rerank -----------------------------------------------------
        t0 = time.perf_counter()
        try:
            ranked = self._reranker.rerank(query, hits, top_n=self._top_n)
        except Exception:
            log.exception("rag.resolve rerank failed — bypassing")
            ranked = hits[: self._top_n]
        stage["rerank"] = _ms_since(t0)

        # --- 8/9. format + citations --------------------------------------
        t0 = time.perf_counter()
        context_text, citations = _format_context(ranked, self._max_chars)
        stage["format"] = _ms_since(t0)

        _log_call(session_id, decision, max_score, len(citations), stage)

        return RetrievalResult(
            context_text=context_text,
            citations=citations,
            max_score=max_score,
            fallback=False,
            route=Route.RAG,
            latency_ms=_ms_since(started),
            stage_timings=stage,
        )


# ---------------------------------------------------------------------------
# Formatting (README §2.4)
# ---------------------------------------------------------------------------


def _format_context(
    ranked: list[ScoredChunk],
    max_chars: int,
) -> tuple[str, list[Citation]]:
    """Render §2.4 bracket-tagged blocks and matching citations.

    Truncates at chunk boundaries: a citation must correspond to a chunk that
    actually fits in the emitted string (README §2.4 hard cap).
    """
    blocks: list[str] = []
    citations: list[Citation] = []
    total_chars = 0

    for i, chunk in enumerate(ranked, start=1):
        textbook = str(chunk.metadata.get("textbook", "Unknown"))
        chapter = str(chunk.metadata.get("chapter", "Unknown"))
        page = chunk.metadata.get("page")
        try:
            page_int = int(page) if page is not None else 0
        except (TypeError, ValueError):
            page_int = 0

        block = f"[{i}] ({textbook}, {chapter}, p.{page_int}) {chunk.text}"
        # Include the joining newline in the budget check (except for the first).
        added = len(block) + (1 if blocks else 0)
        if total_chars + added > max_chars:
            break

        blocks.append(block)
        total_chars += added
        citations.append(
            Citation(
                textbook=textbook,
                chapter=chapter,
                page=page_int,
                chunk_id=chunk.chunk_id,
                score=chunk.score,
            )
        )

    return "\n".join(blocks), citations


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ms_since(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


def _fallback_result(
    route: Route,
    reason: str,
    started: float,
    stage: dict[str, float] | None = None,
) -> RetrievalResult:
    return RetrievalResult(
        context_text="",
        citations=[],
        max_score=0.0,
        fallback=True,
        route=route,
        latency_ms=_ms_since(started),
        stage_timings=dict(stage or {}, error=0.0) if reason else (stage or {}),
    )


def _log_call(
    session_id: str,
    decision: RouteDecision,
    max_score: float,
    n_cites: int,
    stage: dict[str, float],
) -> None:
    # One structured line per call — the debugging surface for the workstream
    # (README Phase 8 non-negotiables).
    log.info(
        "rag.resolve session=%s route=%s reason=%s max=%.3f cites=%d stages=%s",
        session_id,
        decision.route.value,
        decision.reason,
        max_score,
        n_cites,
        {k: round(v, 2) for k, v in stage.items()},
    )


__all__ = ["DefaultRagEngine"]
