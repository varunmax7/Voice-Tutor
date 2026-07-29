"""Phase 5 tests — Chroma vector store correctness and Exit Gate 5 latency.

The **distance-vs-similarity trap** (README Phase 5.3) is asserted numerically
here: an identity query must score > 0.9, an antipodal / unrelated query < 0.5.
Getting this inverted silently breaks the EDDS §13.3 fallback logic.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import pytest

from ai_engine.config.loader import RagSettings, load_settings
from ai_engine.services.rag.contracts import ScoredChunk
from ai_engine.services.rag.vector_client import (
    ChromaVectorStore,
    PineconeVectorStore,
    VectorStoreError,
    _distance_to_similarity,
    get_vector_store,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DIM = 8  # small dim keeps tests fast; behavior is identical to production 384.


def _unit(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _basis(i: int, sign: float = 1.0) -> list[float]:
    v = [0.0] * DIM
    v[i] = sign
    return v


@pytest.fixture
def store(tmp_path: Path) -> ChromaVectorStore:
    return ChromaVectorStore(path=str(tmp_path / "chroma"))


@pytest.fixture
def settings_with_tmp(tmp_path: Path, monkeypatch) -> RagSettings:
    """Return real settings but redirected at a tmp Chroma path."""
    base = load_settings()
    data = base.model_dump()
    data["vector_store"]["chroma"]["path"] = str(tmp_path / "chroma")
    return RagSettings.model_validate(data)


# ---------------------------------------------------------------------------
# Pure conversion — the trap
# ---------------------------------------------------------------------------


def test_distance_to_similarity_boundaries():
    # Identical vectors: distance 0 → similarity 1
    assert _distance_to_similarity(0.0) == pytest.approx(1.0)
    # Orthogonal: distance 1 → similarity 0
    assert _distance_to_similarity(1.0) == pytest.approx(0.0)
    # Antipodal: distance 2 → clamped to 0
    assert _distance_to_similarity(2.0) == 0.0
    # Slight negative distance (Chroma float noise) → clamped to 1
    assert _distance_to_similarity(-1e-9) == 1.0


# ---------------------------------------------------------------------------
# Round-trip: upsert then query
# ---------------------------------------------------------------------------


async def test_identity_query_returns_own_chunk_high_score(store: ChromaVectorStore):
    v = _unit(_basis(0))
    await store.upsert(
        "tg_g7_science",
        [
            ScoredChunk(
                chunk_id="c1",
                text="Photosynthesis converts light into energy.",
                embedding=v,
                metadata={"page": 43, "chapter": "Photosynthesis"},
            ),
        ],
    )
    hits = await store.query("tg_g7_science", v, top_k=1)
    assert len(hits) == 1
    assert hits[0].chunk_id == "c1"
    # README Phase 5 exit gate: near-identical query must score > 0.9.
    assert hits[0].score > 0.9, f"identity similarity should be ~1.0, got {hits[0].score}"
    assert hits[0].text.startswith("Photosynthesis")
    assert hits[0].metadata["page"] == 43


async def test_unrelated_query_scores_below_threshold(store: ChromaVectorStore):
    # Populate several unit-basis chunks, then query with an orthogonal vector.
    chunks = [
        ScoredChunk(chunk_id=f"c{i}", text=f"basis {i}", embedding=_basis(i))
        for i in range(4)
    ]
    await store.upsert("tg_g7_science", chunks)
    # A vector orthogonal to every stored chunk: pointing along dim 7.
    q = _basis(7)
    hits = await store.query("tg_g7_science", q, top_k=4)
    assert hits, "query should still return top_k rows, just low-scoring"
    top_score = max(h.score for h in hits)
    # README Phase 5.3: EDDS §13.3 threshold is 0.50 — orthogonal MUST be below it.
    assert top_score < 0.5, (
        f"orthogonal query should score below the 0.5 fallback threshold; got {top_score}"
    )


async def test_rank_order_matches_similarity(store: ChromaVectorStore):
    # Query vector points primarily along dim 0. Chunk c0 (basis 0) should
    # outrank c1 (mostly basis 0 + a smidge of dim 1) which outranks c3 (dim 3).
    v_c0 = _unit(_basis(0))
    v_c1 = _unit([1.0, 0.3, 0, 0, 0, 0, 0, 0])
    v_c3 = _unit(_basis(3))
    await store.upsert(
        "tg_g7_science",
        [
            ScoredChunk(chunk_id="c0", text="a", embedding=v_c0),
            ScoredChunk(chunk_id="c1", text="b", embedding=v_c1),
            ScoredChunk(chunk_id="c3", text="c", embedding=v_c3),
        ],
    )
    q = _unit(_basis(0))
    hits = await store.query("tg_g7_science", q, top_k=3)
    ranked = [h.chunk_id for h in hits]
    assert ranked[0] == "c0"
    assert ranked[1] == "c1"
    assert ranked[2] == "c3"
    assert hits[0].score >= hits[1].score >= hits[2].score


# ---------------------------------------------------------------------------
# Missing / empty behavior
# ---------------------------------------------------------------------------


async def test_unknown_namespace_returns_empty(store: ChromaVectorStore, caplog):
    caplog.set_level("WARNING")
    hits = await store.query("does_not_exist", _basis(0), top_k=5)
    assert hits == []
    assert any("missing_namespace=does_not_exist" in rec.message for rec in caplog.records)


async def test_query_never_creates_namespace(store: ChromaVectorStore):
    # README Phase 5.5: query on a missing namespace must NOT create it.
    await store.query("phantom", _basis(0), top_k=1)
    assert "phantom" not in await store.list_namespaces()


async def test_upsert_missing_embedding_raises(store: ChromaVectorStore):
    with pytest.raises(VectorStoreError, match="no embedding"):
        await store.upsert(
            "tg_g7_science",
            [ScoredChunk(chunk_id="c1", text="hi", embedding=None)],
        )


async def test_upsert_empty_list_is_noop(store: ChromaVectorStore):
    await store.upsert("tg_g7_science", [])
    assert await store.list_namespaces() == []


async def test_upsert_is_idempotent(store: ChromaVectorStore):
    chunk = ScoredChunk(chunk_id="c1", text="hi", embedding=_unit(_basis(0)))
    await store.upsert("tg_g7_science", [chunk])
    await store.upsert("tg_g7_science", [chunk])
    hits = await store.query("tg_g7_science", _basis(0), top_k=10)
    # Same chunk_id upserted twice → still one row.
    assert len({h.chunk_id for h in hits}) == 1


# ---------------------------------------------------------------------------
# Namespace listing, health, warmup
# ---------------------------------------------------------------------------


async def test_list_namespaces_reports_created(store: ChromaVectorStore):
    await store.upsert("tg_g7_science", [
        ScoredChunk(chunk_id="c1", text="hi", embedding=_basis(0))
    ])
    await store.upsert("tg_g8_math", [
        ScoredChunk(chunk_id="c1", text="hi", embedding=_basis(1))
    ])
    names = await store.list_namespaces()
    assert names == ["tg_g7_science", "tg_g8_math"]


async def test_health_returns_provider_and_counts(store: ChromaVectorStore):
    h = await store.health()
    assert h["provider"] == "chroma"
    assert h["distance"] == "cosine"
    assert h["namespace_count"] == 0


async def test_warmup_no_op_on_empty_store(store: ChromaVectorStore):
    # Must not raise even when there is nothing to warm.
    await store.warmup()


async def test_warmup_touches_each_namespace(store: ChromaVectorStore):
    await store.upsert("tg_g7_science", [
        ScoredChunk(chunk_id="c1", text="hi", embedding=[0.0] * 384)
    ])
    # Warmup uses the settings-derived dim (default 384); ensure it doesn't blow up.
    await store.warmup()


# ---------------------------------------------------------------------------
# Factory + provider selection
# ---------------------------------------------------------------------------


def test_factory_returns_chroma(settings_with_tmp: RagSettings):
    vs = get_vector_store(settings_with_tmp)
    assert isinstance(vs, ChromaVectorStore)


def test_factory_pinecone_disabled_raises(settings_with_tmp: RagSettings):
    data = settings_with_tmp.model_dump()
    data["vector_store"]["provider"] = "pinecone"
    data["vector_store"]["pinecone"]["enabled"] = False
    s = RagSettings.model_validate(data)
    with pytest.raises(VectorStoreError, match="pinecone"):
        get_vector_store(s)


async def test_pinecone_stub_raises_on_use():
    ps = PineconeVectorStore(index="test")
    with pytest.raises(NotImplementedError):
        await ps.query("ns", [0.0], top_k=1)
    with pytest.raises(NotImplementedError):
        await ps.upsert("ns", [])


# ---------------------------------------------------------------------------
# Exit Gate 5 — p95 warm top-12 latency probe.
#
# The strict target is 40ms on N100 (README Phase 5 exit). On a dev Mac this
# should be well under that. We assert a generous ceiling so the test is a
# regression guard, not a hardware benchmark.
# ---------------------------------------------------------------------------


async def test_warm_query_latency_under_ceiling(store: ChromaVectorStore):
    chunks = [
        ScoredChunk(
            chunk_id=f"c{i}",
            text=f"chunk {i}",
            embedding=_unit([float((i + j) % 5) for j in range(DIM)]),
        )
        for i in range(200)
    ]
    await store.upsert("tg_g7_science", chunks)
    q = _unit(_basis(0))
    # Warm the HNSW index.
    await store.query("tg_g7_science", q, top_k=12)

    n = 50
    samples: list[float] = []
    for _ in range(n):
        t0 = time.perf_counter()
        await store.query("tg_g7_science", q, top_k=12)
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    p95 = samples[int(0.95 * n) - 1]
    # Dev-machine sanity ceiling; N100 exit target is 40ms.
    assert p95 < 200.0, f"warm top-12 p95={p95:.2f}ms exceeded dev ceiling"
