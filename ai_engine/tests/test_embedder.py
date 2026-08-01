"""Phase 3 embedder tests (README Exit Gate 3).

The heavy tests skip cleanly when the model files aren't present — CI on a
fresh checkout doesn't need to download 30 MB before the suite goes green.
The unit-level numerics tests always run.

To exercise the full suite locally::

    pip install -e ".[embed-build]"
    python -m ai_engine.services.rag.ingest.download_embedder
    pytest ai_engine/tests/test_embedder.py -v
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ai_engine.config.loader import load_settings
from ai_engine.services.rag import embedder as emb_module
from ai_engine.services.rag.embedder import (
    EmbedderError,
    ONNXEmbedder,
    _l2_normalize,
    _mean_pool,
    get_embedder,
    reset_embedder_for_tests,
)


# ---------------------------------------------------------------------------
# Numerics — always run
# ---------------------------------------------------------------------------


def test_mean_pool_ignores_padding():
    hidden = np.array(
        [[[1.0, 2.0], [3.0, 4.0], [99.0, 99.0]]], dtype=np.float32  # last token is padding
    )
    mask = np.array([[1, 1, 0]], dtype=np.int64)
    pooled = _mean_pool(hidden, mask)
    assert pooled.shape == (1, 2)
    np.testing.assert_allclose(pooled, [[2.0, 3.0]])  # padded row must NOT bias the mean


def test_l2_normalize_produces_unit_vectors():
    x = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    y = _l2_normalize(x)
    # First row unit-norm; zero row survives without NaN (clipped denominator).
    assert np.linalg.norm(y[0]) == pytest.approx(1.0)
    assert not np.isnan(y).any()


# ---------------------------------------------------------------------------
# Missing-file error path — always run
# ---------------------------------------------------------------------------


def test_missing_model_file_raises_helpful_error(tmp_path, monkeypatch):
    settings = load_settings()
    data = settings.model_dump()
    data["embedder"]["model_path"] = str(tmp_path / "does-not-exist.onnx")
    from ai_engine.config.loader import RagSettings

    bad_settings = RagSettings.model_validate(data)
    with pytest.raises(EmbedderError, match="download_embedder"):
        ONNXEmbedder(bad_settings)


# ---------------------------------------------------------------------------
# End-to-end tests — skipped when model files missing
# ---------------------------------------------------------------------------


def _model_files_present() -> bool:
    s = load_settings()
    return Path(s.embedder.model_path).is_file() and (
        Path(s.embedder.tokenizer_path) / "tokenizer.json"
    ).is_file()


requires_model = pytest.mark.skipif(
    not _model_files_present(),
    reason="run `python -m ai_engine.services.rag.ingest.download_embedder` first",
)


@pytest.fixture(autouse=True)
def _reset_singleton():
    reset_embedder_for_tests(None)
    yield
    reset_embedder_for_tests(None)


@pytest.fixture
def embedder() -> ONNXEmbedder:
    return get_embedder()


@requires_model
def test_encode_query_shape_and_norm(embedder):
    v = embedder.encode_query("what is photosynthesis")
    assert v.shape == (embedder.dim,)
    assert v.dtype == np.float32
    assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-3)


@requires_model
def test_encode_deterministic(embedder):
    a = embedder.encode_query("same input")
    b = embedder.encode_query("same input")
    np.testing.assert_allclose(a, b)


@requires_model
def test_encode_passages_batch_shape(embedder):
    texts = ["hello world", "photosynthesis makes glucose", "the sun is bright"]
    m = embedder.encode_passages(texts)
    assert m.shape == (3, embedder.dim)
    # Each row unit-norm.
    norms = np.linalg.norm(m, axis=1)
    np.testing.assert_allclose(norms, [1.0, 1.0, 1.0], atol=1e-3)


@requires_model
def test_encode_passages_empty_returns_empty(embedder):
    m = embedder.encode_passages([])
    assert m.shape == (0, embedder.dim)


@requires_model
def test_multilingual_encoding_works(embedder):
    # te / hi / en all produce finite unit vectors — no NaN, no tokenizer crash.
    for text in [
        "photosynthesis",
        "प्रकाश संश्लेषण क्या है",
        "కిరణజన్య సంయోగక్రియ అంటే ఏమిటి",
    ]:
        v = embedder.encode_query(text)
        assert np.isfinite(v).all()
        assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-3)


@requires_model
def test_e5_prefix_changes_output(embedder):
    """README Phase 3.3: skipping E5 prefixes silently degrades recall.

    Prove the prefix is actually being applied by encoding the same raw text
    as a query vs a passage — the vectors must differ.
    """
    q = embedder.encode_query("photosynthesis")
    p = embedder.encode_passages(["photosynthesis"])[0]
    # Same text but different prefix ⇒ vectors are not identical.
    assert not np.allclose(q, p, atol=1e-4)


@requires_model
def test_warmup_is_idempotent(embedder):
    embedder.warmup()
    embedder.warmup()  # second call is a no-op — must not raise


@requires_model
def test_singleton_reused_across_calls():
    a = get_embedder()
    b = get_embedder()
    assert a is b
