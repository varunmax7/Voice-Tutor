"""Phase 8 orchestrator tests (README Exit Gate 8).

Uses fully mocked dependencies — no ONNX / Chroma required, so the file runs
green even when the model files haven't been downloaded. The end-to-end wiring
is covered by ``test_rag_engine_integration.py`` when the corpus is built.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from ai_engine.config.loader import load_settings
from ai_engine.core.context_engine import ContextEngine, reset_engine_for_tests
from ai_engine.services.rag.contracts import (
    ClientContext,
    RetrievalResult,
    Route,
    ScoredChunk,
)
from ai_engine.services.rag.rag_engine import DefaultRagEngine, _format_context
from ai_engine.services.rag.reranker import RagReranker
from ai_engine.services.rag.router import RagRouter


# ---------------------------------------------------------------------------
# Fixtures / stubs
# ---------------------------------------------------------------------------


class StubEmbedder:
    dim = 4

    def __init__(self) -> None:
        self.calls = 0

    def encode_query(self, query: str) -> np.ndarray:
        self.calls += 1
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def warmup(self) -> None:
        pass


class StubVectorStore:
    def __init__(self, hits: list[ScoredChunk] | None = None, raise_on_query: bool = False):
        self._hits = hits or []
        self._raise = raise_on_query
        self.calls = 0

    async def upsert(self, namespace, chunks):
        pass

    async def query(self, namespace, vector, top_k):
        self.calls += 1
        if self._raise:
            raise RuntimeError("chroma dead")
        return list(self._hits[:top_k])

    async def list_namespaces(self):
        return ["tg_g7_science"]

    async def health(self):
        return {"provider": "stub", "namespaces": ["tg_g7_science"]}

    async def warmup(self):
        pass


@dataclass
class StubHW:
    cpu: str = "Intel N100"
    cores: int = 4

    def cpu_model(self) -> str:
        return self.cpu

    def physical_cores(self) -> int:
        return self.cores


@pytest.fixture(autouse=True)
def _reset_singleton():
    reset_engine_for_tests(None)
    yield
    reset_engine_for_tests(None)


@pytest.fixture
def settings():
    return load_settings()


@pytest.fixture
def context_engine(settings):
    return ContextEngine(
        session_ttl_seconds=settings.context.session_ttl_seconds,
        purge_interval_seconds=settings.context.purge_interval_seconds,
    )


@pytest.fixture
def router(settings):
    return RagRouter(settings)  # L1-only is enough for these tests


@pytest.fixture
def reranker(settings):
    return RagReranker(settings, hardware=StubHW())


def _mk_hit(idx: int, score: float, page: int = 43) -> ScoredChunk:
    return ScoredChunk(
        chunk_id=f"c{idx:02d}",
        text=f"chunk body {idx}",
        score=score,
        metadata={
            "textbook": "7th Class Science",
            "chapter": "Photosynthesis",
            "page": page,
            "grade": "7",
            "subject": "science",
        },
    )


def _mk_engine(
    settings,
    context_engine,
    router,
    reranker,
    *,
    embedder=None,
    vector_store=None,
) -> DefaultRagEngine:
    return DefaultRagEngine(
        settings,
        context_engine=context_engine,
        router=router,
        embedder=embedder or StubEmbedder(),
        vector_store=vector_store or StubVectorStore(),
        reranker=reranker,
    )


# ---------------------------------------------------------------------------
# Router short-circuits — no retrieval work touched
# ---------------------------------------------------------------------------


async def test_direct_route_short_circuits_before_embed(
    settings, context_engine, router, reranker
):
    emb = StubEmbedder()
    store = StubVectorStore()
    engine = _mk_engine(settings, context_engine, router, reranker,
                        embedder=emb, vector_store=store)
    await context_engine.bind("s1", {"grade": "7", "subject": "science"})

    r = await engine.resolve("s1", "hello")  # greeting → DIRECT
    assert r.route is Route.DIRECT
    assert r.fallback is True
    assert r.context_text == ""
    assert emb.calls == 0
    assert store.calls == 0


async def test_clarify_route_returns_fallback(settings, context_engine, router, reranker):
    engine = _mk_engine(settings, context_engine, router, reranker)
    await context_engine.bind("s2", {"grade": "7", "subject": "science"})
    r = await engine.resolve("s2", "ok")  # 2 chars → CLARIFY
    assert r.route is Route.CLARIFY
    assert r.fallback is True


async def test_unbound_context_forces_direct(settings, context_engine, router, reranker):
    engine = _mk_engine(settings, context_engine, router, reranker)
    # No bind → get() returns default ClientContext with no grade/subject.
    r = await engine.resolve("s3", "explain chapter 3 of the textbook")
    assert r.route is Route.DIRECT
    assert r.fallback is True


# ---------------------------------------------------------------------------
# RAG success path
# ---------------------------------------------------------------------------


async def test_rag_success_returns_context_and_citations(
    settings, context_engine, router, reranker
):
    hits = [_mk_hit(i, 0.9 - 0.05 * i, page=43 + i) for i in range(5)]
    engine = _mk_engine(settings, context_engine, router, reranker,
                        vector_store=StubVectorStore(hits))
    await context_engine.bind("s4", {"grade": "7", "subject": "science"})

    r = await engine.resolve("s4", "explain chapter 3 of the textbook")
    assert r.route is Route.RAG
    assert r.fallback is False
    assert r.max_score == pytest.approx(0.9)
    # top_n from config (default 4) — should have at most that many citations.
    assert 1 <= len(r.citations) <= settings.retrieval.top_n
    # §2.4 format: bracket tag + (textbook, chapter, p.N)
    assert r.context_text.startswith("[1] (7th Class Science, Photosynthesis, p.43)")
    assert r.stage_timings["embed"] >= 0
    assert r.stage_timings["vector"] >= 0


async def test_rag_below_threshold_falls_back(settings, context_engine, router, reranker):
    # All hits below the 0.50 similarity threshold → EDDS §13.3 fallback.
    hits = [_mk_hit(i, 0.10) for i in range(3)]
    engine = _mk_engine(settings, context_engine, router, reranker,
                        vector_store=StubVectorStore(hits))
    await context_engine.bind("s5", {"grade": "7", "subject": "science"})

    r = await engine.resolve("s5", "chapter 3 please")
    assert r.route is Route.RAG
    assert r.fallback is True
    assert r.context_text == ""
    assert r.max_score == pytest.approx(0.10)


async def test_rag_empty_hits_falls_back(settings, context_engine, router, reranker):
    engine = _mk_engine(settings, context_engine, router, reranker,
                        vector_store=StubVectorStore([]))
    await context_engine.bind("s6", {"grade": "7", "subject": "science"})
    r = await engine.resolve("s6", "chapter 3 please")
    assert r.fallback is True
    assert r.context_text == ""


# ---------------------------------------------------------------------------
# Never-raises contract
# ---------------------------------------------------------------------------


async def test_vector_store_exception_returns_fallback(
    settings, context_engine, router, reranker
):
    store = StubVectorStore(raise_on_query=True)
    engine = _mk_engine(settings, context_engine, router, reranker, vector_store=store)
    await context_engine.bind("s7", {"grade": "7", "subject": "science"})
    r = await engine.resolve("s7", "chapter 3 please")
    assert isinstance(r, RetrievalResult)
    assert r.fallback is True
    assert r.route is Route.RAG


async def test_embedder_exception_returns_fallback(
    settings, context_engine, router, reranker
):
    class Boom:
        def encode_query(self, q):
            raise RuntimeError("onnx dead")

        def warmup(self):
            pass

    engine = _mk_engine(settings, context_engine, router, reranker, embedder=Boom())
    await context_engine.bind("s8", {"grade": "7", "subject": "science"})
    r = await engine.resolve("s8", "chapter 3 please")
    assert r.fallback is True
    assert r.route is Route.RAG


async def test_timeout_returns_fallback(settings, context_engine, router, reranker):
    class SlowStore(StubVectorStore):
        async def query(self, namespace, vector, top_k):
            await asyncio.sleep(1.0)
            return []

    # Override settings to a tight timeout.
    from ai_engine.config.loader import RagSettings

    data = settings.model_dump()
    data["timeout_ms"] = 30
    tight = RagSettings.model_validate(data)

    engine = _mk_engine(tight, context_engine, router, reranker,
                        vector_store=SlowStore())
    await context_engine.bind("s9", {"grade": "7", "subject": "science"})
    r = await engine.resolve("s9", "chapter 3 please")
    assert r.fallback is True


# ---------------------------------------------------------------------------
# Formatter — README §2.4 contract
# ---------------------------------------------------------------------------


def test_formatter_truncates_at_chunk_boundary():
    hits = [
        ScoredChunk(chunk_id="a", text="x" * 500, score=0.9,
                    metadata={"textbook": "T", "chapter": "C", "page": 1}),
        ScoredChunk(chunk_id="b", text="y" * 500, score=0.8,
                    metadata={"textbook": "T", "chapter": "C", "page": 2}),
        ScoredChunk(chunk_id="c", text="z" * 500, score=0.7,
                    metadata={"textbook": "T", "chapter": "C", "page": 3}),
    ]
    text, cites = _format_context(hits, max_chars=800)
    # Only chunks that FIT get citations. No mid-chunk truncation.
    assert len(cites) == len(text.split("\n"))
    assert len(text) <= 800
    # Every emitted block starts with its numeric tag.
    for i, block in enumerate(text.split("\n"), start=1):
        assert block.startswith(f"[{i}] ")


def test_formatter_handles_empty_hits():
    text, cites = _format_context([], max_chars=1000)
    assert text == ""
    assert cites == []
