"""CentroidStore tests — router L3 backing data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ai_engine.services.rag.centroids import CentroidStore, compute_centroid, save_centroids


def test_compute_centroid_returns_unit_vector():
    v = compute_centroid(np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32))
    assert v.shape == (3,)
    assert np.linalg.norm(v) == pytest.approx(1.0)


def test_compute_centroid_empty_matrix():
    v = compute_centroid(np.zeros((0, 4), dtype=np.float32))
    assert v.shape == (4,)
    assert not np.any(v)


def test_compute_centroid_zero_mean_survives_without_nan():
    # Opposite vectors → mean is zero → no divide-by-zero on normalization.
    v = compute_centroid(np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32))
    assert not np.isnan(v).any()


def test_save_and_load_round_trip(tmp_path: Path):
    path = tmp_path / "centroids.npz"
    payload = {
        "tg_g7_science": np.array([1.0, 0.0, 0.0], dtype=np.float32),
        "tg_g8_math":    np.array([0.0, 1.0, 0.0], dtype=np.float32),
    }
    save_centroids(path, payload)

    store = CentroidStore(path)
    assert set(store.namespaces()) == {"tg_g7_science", "tg_g8_math"}
    # Identity query against its own centroid → cosine ~1.0
    assert store.score("tg_g7_science", [1.0, 0.0, 0.0]) == pytest.approx(1.0)
    # Orthogonal → 0
    assert store.score("tg_g7_science", [0.0, 1.0, 0.0]) == pytest.approx(0.0)


def test_missing_file_gives_zero_scores_without_raising(tmp_path: Path):
    store = CentroidStore(tmp_path / "does-not-exist.npz")
    assert store.namespaces() == []
    # Router must be able to keep going.
    assert store.score("any_namespace", [1.0, 0.0, 0.0]) == 0.0


def test_unknown_namespace_scores_zero(tmp_path: Path):
    path = tmp_path / "c.npz"
    save_centroids(path, {"tg_g7_science": np.array([1.0, 0.0], dtype=np.float32)})
    store = CentroidStore(path)
    assert store.score("tg_g99_history", [1.0, 0.0]) == 0.0


def test_shape_mismatch_scores_zero(tmp_path: Path, caplog):
    path = tmp_path / "c.npz"
    save_centroids(path, {"tg_g7_science": np.array([1.0, 0.0, 0.0], dtype=np.float32)})
    store = CentroidStore(path)
    caplog.set_level("WARNING", logger="ai_engine.services.rag.centroids")
    assert store.score("tg_g7_science", [1.0, 0.0]) == 0.0
    assert any("shape mismatch" in rec.message for rec in caplog.records)
