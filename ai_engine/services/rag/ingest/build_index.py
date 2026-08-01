"""Dev-only CLI: build a Chroma namespace + router centroid from a JSONL corpus.

Reads pages from ``ai_engine/data/corpus/{grade}/{subject}/*.jsonl``, chunks
them (page-boundary, tokenizer-aware via the embedder), embeds each chunk in
batches, upserts into the namespace ``tg_g{grade}_{subject}``, then updates
``ai_engine/data/router/centroids.npz`` with the mean-of-embeddings for that
namespace so the router L3 layer has something to compare against.

Not imported by the FastAPI app (README §1.3 keeps ingest out of the request
graph). Run::

    python -m ai_engine.services.rag.ingest.build_index --grade 7 --subject science --rebuild

Prints chunk count, collection name, wall time (README Phase 4.6).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import time
from pathlib import Path

import numpy as np

from ai_engine.config.loader import load_settings
from ai_engine.services.rag.centroids import compute_centroid, save_centroids
from ai_engine.services.rag.contracts import ScoredChunk
from ai_engine.services.rag.embedder import get_embedder
from ai_engine.services.rag.ingest.chunker import (
    Tokenizer,
    chunk_pages,
    load_page_records,
)
from ai_engine.services.rag.vector_client import get_vector_store

log = logging.getLogger("build_index")


class _EmbedderTokenizerAdapter:
    """Bridge the embedder's Rust ``Tokenizer`` into the chunker's Protocol.

    The chunker only needs ``encode(text) -> list[int]`` — we return the fast
    tokenizer's token ids (real subword tokens, matching what the model will
    actually see at inference time).
    """

    def __init__(self, hf_tokenizer):
        self._t = hf_tokenizer

    def encode(self, text: str) -> list[int]:
        return list(self._t.encode(text).ids)


def _namespace_for(settings, grade: str, subject: str) -> str:
    return settings.namespace.pattern.format(grade=grade.lower(), subject=subject.lower())


def _corpus_files(grade: str, subject: str) -> list[Path]:
    root = Path(f"ai_engine/data/corpus/{grade}/{subject}")
    if not root.is_dir():
        raise FileNotFoundError(
            f"corpus root not found: {root} — expected {{grade}}/{{subject}}/*.jsonl"
        )
    files = sorted(root.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no .jsonl files under {root}")
    return files


async def _rebuild(grade: str, subject: str, *, drop_existing: bool) -> tuple[int, str, float]:
    started = time.perf_counter()
    settings = load_settings()

    embedder = get_embedder(settings)
    embedder.warmup()

    # Adapter must be built AFTER the embedder is constructed — that's when
    # the underlying tokenizer is loaded from disk.
    tokenizer_adapter: Tokenizer = _EmbedderTokenizerAdapter(embedder._tokenizer)  # noqa: SLF001

    # 1. Chunk every page across every file for the subject.
    all_chunks: list[ScoredChunk] = []
    for f in _corpus_files(grade, subject):
        records = load_page_records(f)
        chunks = chunk_pages(
            records,
            grade=grade,
            subject=subject,
            tokenizer=tokenizer_adapter,
            target_tokens=settings.chunking.target_tokens,
            overlap_tokens=settings.chunking.overlap_tokens,
        )
        log.info("chunked %s -> %d chunks", f.name, len(chunks))
        all_chunks.extend(chunks)

    if not all_chunks:
        raise RuntimeError("no chunks produced from corpus — nothing to index")

    # 2. Embed the chunk texts in batches.
    embeddings = embedder.encode_passages([c.text for c in all_chunks])
    log.info("embedded %d chunks -> matrix %s", len(all_chunks), embeddings.shape)

    # Attach embeddings back to the ScoredChunk records — Chroma upsert needs them.
    embedded_chunks: list[ScoredChunk] = []
    for c, v in zip(all_chunks, embeddings, strict=True):
        embedded_chunks.append(c.model_copy(update={"embedding": v.tolist()}))

    # 3. Upsert into the namespace. Drop the collection first if --rebuild
    # was passed, so re-runs don't accumulate stale chunks whose text has
    # since changed (chunk_id is stable but text/metadata may not be).
    namespace = _namespace_for(settings, grade, subject)
    store = get_vector_store(settings)
    if drop_existing:
        # Chroma's client has a delete_collection call; use it via the raw
        # backend attribute to keep vector_client's interface minimal.
        try:
            store._client.delete_collection(name=namespace)  # noqa: SLF001
            store._collections.pop(namespace, None)  # noqa: SLF001
            log.info("dropped existing collection %s", namespace)
        except Exception:
            pass  # collection did not exist yet — fine

    await store.upsert(namespace, embedded_chunks)
    log.info("upserted %d chunks into namespace %s", len(embedded_chunks), namespace)

    # 4. Compute + persist centroid for router L3.
    centroid_path = Path(settings.router.fasttext_model).parent / "centroids.npz"
    existing: dict[str, np.ndarray] = {}
    if centroid_path.is_file():
        with np.load(centroid_path, allow_pickle=False) as data:
            existing = {name: data[name] for name in data.files}
    existing[namespace] = compute_centroid(embeddings)
    save_centroids(centroid_path, existing)
    log.info("centroid updated for %s in %s", namespace, centroid_path)

    elapsed = time.perf_counter() - started
    return len(embedded_chunks), namespace, elapsed


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    p = argparse.ArgumentParser(prog="build_index", description=__doc__)
    p.add_argument("--grade", required=True, help="Grade, e.g. '7'")
    p.add_argument("--subject", required=True, help="Subject, e.g. 'science'")
    p.add_argument(
        "--rebuild",
        action="store_true",
        help="Drop the existing Chroma collection before upserting (default: incremental).",
    )
    args = p.parse_args(argv)

    n, ns, elapsed = asyncio.run(
        _rebuild(args.grade, args.subject, drop_existing=args.rebuild)
    )
    print(f"OK  namespace={ns}  chunks={n}  wall={elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
