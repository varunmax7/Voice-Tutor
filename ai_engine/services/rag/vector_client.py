"""Vector store implementations (README Phase 5, EDDS Ch. 13).

Contract: ``IVectorStore`` (see ``contracts.py``).

Two backends:
  * ``ChromaVectorStore`` — the default, offline, one collection per namespace,
    HNSW with cosine space.
  * ``PineconeVectorStore`` — cloud stub; only importable when
    ``vector_store.pinecone.enabled`` is true. Kept out of the module top-level
    import to preserve the offline-first contract (README §0.6).

**The score-conversion trap (README Phase 5.3):** Chroma returns *distance*,
not similarity. In cosine space, ``similarity = 1 - distance``. The EDDS §13.3
threshold of 0.50 is a *similarity*. Getting this backwards inverts the entire
fallback logic. See ``test_vector_client.py`` for the numeric assertion.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from ai_engine.config import RagSettings, get_settings
from ai_engine.services.rag.contracts import ScoredChunk

log = logging.getLogger(__name__)


class VectorStoreError(RuntimeError):
    """Raised for misconfiguration or unrecoverable backend errors."""


def _distance_to_similarity(distance: float) -> float:
    """Cosine distance → similarity, clamped to [0, 1].

    Chroma's cosine distance is in [0, 2] (returning ``1 - cos_sim`` before
    normalization, which can exceed 1 for antipodal vectors). We clamp so
    ``ScoredChunk.score`` stays inside its Pydantic bound.
    """
    sim = 1.0 - float(distance)
    if sim < 0.0:
        return 0.0
    if sim > 1.0:
        return 1.0
    return sim


class ChromaVectorStore:
    """Persistent local Chroma store, one collection per namespace.

    Chroma's client is synchronous; every method wraps its I/O in
    ``asyncio.to_thread`` so the FastAPI event loop is never blocked.
    """

    def __init__(self, path: str, distance: str = "cosine") -> None:
        # Lazy chromadb import — keeps the module importable in environments
        # that haven't installed the dep yet (e.g. Rishanth's unit tests that
        # only need the contract).
        try:
            import chromadb
        except ImportError as e:  # pragma: no cover — import-time environment
            raise VectorStoreError(
                "chromadb is not installed; add it to requirements or use a stub store"
            ) from e

        self._distance = distance
        self._client = chromadb.PersistentClient(path=path)
        # Cache Collection handles so we don't re-fetch metadata each call.
        self._collections: dict[str, Any] = {}

    # ---------------------------------------------------------- internals

    def _get_or_create_collection(self, namespace: str, *, create: bool) -> Any | None:
        cached = self._collections.get(namespace)
        if cached is not None:
            return cached
        if create:
            # get_or_create is idempotent — safe against a concurrent creator.
            col = self._client.get_or_create_collection(
                name=namespace,
                metadata={"hnsw:space": self._distance},
            )
        else:
            # README Phase 5.5: NEVER auto-create at query time. Missing
            # namespace means the ingest hasn't been run — return None so
            # the caller can log and hand back an empty result.
            try:
                col = self._client.get_collection(name=namespace)
            except Exception:
                return None
        self._collections[namespace] = col
        return col

    def _upsert_sync(self, namespace: str, chunks: list[ScoredChunk]) -> None:
        col = self._get_or_create_collection(namespace, create=True)
        ids = [c.chunk_id for c in chunks]
        embeddings: list[list[float]] = []
        for c in chunks:
            if c.embedding is None:
                raise VectorStoreError(
                    f"chunk {c.chunk_id!r} has no embedding; embedder must run before upsert"
                )
            embeddings.append(c.embedding)
        documents = [c.text for c in chunks]
        # Chroma rejects empty dicts as metadata in some versions; substitute a
        # single-key placeholder so retrieval still surfaces the doc.
        metadatas = [
            (c.metadata if c.metadata else {"_": ""}) for c in chunks
        ]
        col.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def _query_sync(
        self,
        namespace: str,
        vector: list[float],
        top_k: int,
    ) -> list[ScoredChunk]:
        col = self._get_or_create_collection(namespace, create=False)
        if col is None:
            log.warning("vector_store.query missing_namespace=%s", namespace)
            return []
        res = col.query(
            query_embeddings=[vector],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        ids = (res.get("ids") or [[]])[0]
        if not ids:
            return []
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        out: list[ScoredChunk] = []
        for i, chunk_id in enumerate(ids):
            meta = metas[i] if i < len(metas) and metas[i] else {}
            # Strip the internal placeholder key introduced during upsert.
            if isinstance(meta, dict):
                meta = {k: v for k, v in meta.items() if k != "_"}
            out.append(
                ScoredChunk(
                    chunk_id=chunk_id,
                    text=docs[i] if i < len(docs) else "",
                    score=_distance_to_similarity(dists[i]),
                    metadata=meta,
                )
            )
        return out

    def _list_namespaces_sync(self) -> list[str]:
        # Chroma's list_collections returns Collection objects across versions
        # and (0.5+) can return names directly. Handle both shapes.
        cols = self._client.list_collections()
        names: list[str] = []
        for c in cols:
            if isinstance(c, str):
                names.append(c)
            else:
                names.append(getattr(c, "name", str(c)))
        return sorted(names)

    # ------------------------------------------------------------- IVectorStore

    async def upsert(self, namespace: str, chunks: list[ScoredChunk]) -> None:
        if not chunks:
            return
        await asyncio.to_thread(self._upsert_sync, namespace, chunks)

    async def query(
        self,
        namespace: str,
        vector: list[float],
        top_k: int,
    ) -> list[ScoredChunk]:
        if top_k <= 0:
            return []
        return await asyncio.to_thread(self._query_sync, namespace, vector, top_k)

    async def list_namespaces(self) -> list[str]:
        return await asyncio.to_thread(self._list_namespaces_sync)

    async def health(self) -> dict:
        names = await self.list_namespaces()
        return {
            "provider": "chroma",
            "distance": self._distance,
            "namespaces": names,
            "namespace_count": len(names),
        }

    async def warmup(self) -> None:
        """Page each known HNSW index into memory with a dummy query.

        README Phase 5.6: cold first-query is a real latency spike; do it
        before the first turn lands, not during it.
        """
        names = await self.list_namespaces()
        if not names:
            return
        # Zero vector is fine as a warmup probe — we don't care what comes back.
        # Dimension: pull from config so it stays coupled to the embedder.
        try:
            dim = get_settings().embedder.dim
        except Exception:
            dim = 384
        probe = [0.0] * dim
        for ns in names:
            try:
                await self.query(ns, probe, top_k=1)
            except Exception:  # pragma: no cover — best-effort warmup
                log.exception("vector_store.warmup failed for namespace=%s", ns)


class PineconeVectorStore:
    """Cloud Pinecone backend. Stub — full impl arrives with the online profile.

    Constructing this on the offline profile is a config error (README §0.6).
    """

    def __init__(self, index: str) -> None:
        self._index = index

    async def upsert(self, namespace: str, chunks: list[ScoredChunk]) -> None:
        raise NotImplementedError("PineconeVectorStore is not implemented on the offline profile")

    async def query(
        self,
        namespace: str,
        vector: list[float],
        top_k: int,
    ) -> list[ScoredChunk]:
        raise NotImplementedError("PineconeVectorStore is not implemented on the offline profile")

    async def list_namespaces(self) -> list[str]:
        raise NotImplementedError

    async def health(self) -> dict:
        return {"provider": "pinecone", "index": self._index, "status": "stub"}


# --------------------------------------------------------------------------- factory


def get_vector_store(settings: RagSettings | None = None):
    """Return the configured IVectorStore instance."""
    s = settings or get_settings()
    provider = s.vector_store.provider
    if provider == "chroma":
        return ChromaVectorStore(
            path=s.vector_store.chroma.path,
            distance=s.vector_store.chroma.distance,
        )
    if provider == "pinecone":
        if not s.vector_store.pinecone.enabled:
            # README §0.6: offline profile MUST keep Pinecone disabled.
            raise VectorStoreError(
                "vector_store.provider=pinecone but pinecone.enabled=false"
            )
        return PineconeVectorStore(index=s.vector_store.pinecone.index)
    raise VectorStoreError(f"unknown vector_store.provider={provider!r}")


__all__ = [
    "ChromaVectorStore",
    "PineconeVectorStore",
    "VectorStoreError",
    "get_vector_store",
]
