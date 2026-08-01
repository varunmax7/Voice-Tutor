"""Per-namespace centroid store — Router L3 backing data (README Phase 7 L3).

At build time the ingest CLI computes ``mean(embedding for chunk in namespace)``
and persists all centroids to ``data/router/centroids.npz``. At runtime the
router loads the file once and answers ``score(namespace, query_vec)`` with
plain cosine (dot product on unit vectors).

**Missing file semantics:** the store still constructs; every ``score()``
returns ``0.0`` — safely below any threshold, so the router falls through to
its default fallback (DIRECT). Never raise on missing centroids: the router
must degrade gracefully.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


class CentroidStore:
    """Loads and serves per-namespace centroid vectors.

    Implements the router's ``CentroidScorer`` Protocol (see
    ``services/rag/router.py``). Query vectors are assumed already
    L2-normalized — the embedder guarantees this.
    """

    def __init__(self, path: str | Path):
        self._path = Path(path)
        self._centroids: dict[str, np.ndarray] = {}
        self._load()

    def _load(self) -> None:
        if not self._path.is_file():
            log.warning(
                "centroid store: %s not found — L3 will always score 0.0. "
                "Run `python -m ai_engine.services.rag.ingest.build_index` to populate.",
                self._path,
            )
            return
        with np.load(self._path, allow_pickle=False) as data:
            for name in data.files:
                v = data[name].astype(np.float32)
                # Persisted centroids are L2-normalized so cosine collapses to
                # a dot product; enforce it on load in case an older file drifted.
                n = np.linalg.norm(v)
                if n > 0:
                    v = v / n
                self._centroids[name] = v
        log.info("centroid store loaded %d namespaces from %s", len(self._centroids), self._path)

    # --------------------------------------------------------- public

    def namespaces(self) -> list[str]:
        return sorted(self._centroids.keys())

    def score(self, namespace: str, query_vector: list[float] | np.ndarray) -> float:
        """Cosine similarity of ``query_vector`` against ``namespace``'s centroid.

        Returns 0.0 when the namespace has no persisted centroid.
        """
        c = self._centroids.get(namespace)
        if c is None:
            return 0.0
        q = np.asarray(query_vector, dtype=np.float32)
        if q.shape != c.shape:
            log.warning(
                "centroid score: shape mismatch namespace=%s q=%s c=%s → 0.0",
                namespace, q.shape, c.shape,
            )
            return 0.0
        # Query is already unit-norm from the embedder; centroid was normalized
        # on load. Cosine = dot.
        return float(np.dot(q, c))


def compute_centroid(vectors: np.ndarray) -> np.ndarray:
    """Mean-then-L2-normalize a (n, dim) matrix. Empty input → zero vector."""
    if vectors.shape[0] == 0:
        return np.zeros(vectors.shape[1] if vectors.ndim == 2 else 0, dtype=np.float32)
    mean = vectors.mean(axis=0)
    n = np.linalg.norm(mean)
    if n <= 0:
        return mean.astype(np.float32)
    return (mean / n).astype(np.float32)


def save_centroids(path: str | Path, centroids: dict[str, np.ndarray]) -> None:
    """Persist ``{namespace: vector}`` to a compressed npz file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    # np.savez wants keyword args — spread the dict.
    np.savez(p, **{k: v.astype(np.float32) for k, v in centroids.items()})


__all__ = ["CentroidStore", "compute_centroid", "save_centroids"]
