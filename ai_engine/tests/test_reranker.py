"""Phase 6 reranker tests (README Exit Gate 6).

Focus:
  * Bypass decision is resolved at construction time, per README Phase 6.4.
  * Passthrough returns identical schema, top-N slice, in original order.
  * ``enabled: on`` path fails loudly because the real ONNX model is not
    yet shipped — protects against a silent "I thought reranking was on"
    misconfiguration on the target hardware profile.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from ai_engine.config.loader import RagSettings, load_settings
from ai_engine.services.rag.contracts import ScoredChunk
from ai_engine.services.rag.reranker import RagReranker


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@dataclass
class StubHW:
    cpu: str
    cores: int

    def cpu_model(self) -> str:
        return self.cpu

    def physical_cores(self) -> int:
        return self.cores


def _chunks(n: int) -> list[ScoredChunk]:
    return [
        ScoredChunk(
            chunk_id=f"c{i:02d}",
            text=f"chunk {i}",
            score=1.0 - i * 0.05,  # descending, matches vector-store ordering
            metadata={"page": i},
        )
        for i in range(n)
    ]


def _settings_with_rerank(base: RagSettings, **rerank_overrides) -> RagSettings:
    """Return a settings object with rerank.* fields overridden.

    RagSettings is frozen, so we roundtrip through model_dump/model_validate.
    """
    data = base.model_dump()
    data["rerank"].update(rerank_overrides)
    return RagSettings.model_validate(data)


@pytest.fixture
def base_settings():
    return load_settings()


# ---------------------------------------------------------------------------
# Bypass decision resolution
# ---------------------------------------------------------------------------


def test_enabled_off_always_bypasses(base_settings):
    s = _settings_with_rerank(base_settings, enabled="off")
    r = RagReranker(s, hardware=StubHW("Ryzen 9 7950X", 16))
    assert r.bypassed is True


def test_auto_missing_detector_defaults_to_bypass(base_settings):
    s = _settings_with_rerank(base_settings, enabled="auto")
    r = RagReranker(s, hardware=None)
    assert r.bypassed is True


def test_auto_matches_bypass_cpu_pattern(base_settings):
    s = _settings_with_rerank(base_settings, enabled="auto")
    r = RagReranker(s, hardware=StubHW("Intel(R) N100 @ 0.80GHz", 4))
    assert r.bypassed is True


def test_auto_cores_below_threshold_bypasses(base_settings):
    s = _settings_with_rerank(
        base_settings, enabled="auto", bypass_if_cores_lt=6
    )
    r = RagReranker(s, hardware=StubHW("Intel Core i5-1240P", 4))
    assert r.bypassed is True


def test_auto_strong_cpu_does_not_bypass(base_settings):
    s = _settings_with_rerank(base_settings, enabled="auto")
    r = RagReranker(s, hardware=StubHW("Intel Core i5-1240P", 12))
    assert r.bypassed is False


def test_enabled_on_forces_active_regardless_of_hardware(base_settings):
    s = _settings_with_rerank(base_settings, enabled="on")
    r = RagReranker(s, hardware=StubHW("Intel N100", 2))
    assert r.bypassed is False


# ---------------------------------------------------------------------------
# Passthrough behaviour (bypassed mode)
# ---------------------------------------------------------------------------


def test_bypass_returns_top_n_unchanged(base_settings):
    s = _settings_with_rerank(base_settings, enabled="off")
    r = RagReranker(s)
    chunks = _chunks(12)
    out = r.rerank("any query", chunks)
    assert len(out) == s.retrieval.top_n  # config-driven default (4)
    # Same objects, same order — no reranking, no cloning.
    assert out == chunks[: s.retrieval.top_n]


def test_bypass_respects_explicit_top_n(base_settings):
    s = _settings_with_rerank(base_settings, enabled="off")
    r = RagReranker(s)
    out = r.rerank("q", _chunks(10), top_n=2)
    assert len(out) == 2


def test_bypass_empty_input_returns_empty(base_settings):
    s = _settings_with_rerank(base_settings, enabled="off")
    r = RagReranker(s)
    assert r.rerank("q", []) == []


def test_bypass_fewer_than_top_n_returns_all(base_settings):
    s = _settings_with_rerank(base_settings, enabled="off")
    r = RagReranker(s)
    chunks = _chunks(2)
    out = r.rerank("q", chunks)
    assert out == chunks  # top_n=4 but only 2 available


# ---------------------------------------------------------------------------
# enabled=on path — model not yet shipped
# ---------------------------------------------------------------------------


def test_enabled_on_rerank_raises_until_model_lands(base_settings):
    s = _settings_with_rerank(base_settings, enabled="on")
    r = RagReranker(s, hardware=StubHW("Ryzen 9 7950X", 16))
    with pytest.raises(NotImplementedError, match="bge-reranker-base-int8"):
        r.rerank("q", _chunks(5))


# ---------------------------------------------------------------------------
# Startup logging (README Phase 6.4)
# ---------------------------------------------------------------------------


def test_bypass_mode_logged_at_startup(base_settings, caplog):
    caplog.set_level("INFO", logger="ai_engine.services.rag.reranker")
    s = _settings_with_rerank(base_settings, enabled="auto")
    RagReranker(s, hardware=StubHW("Intel N100", 4))
    msgs = [rec.message for rec in caplog.records]
    assert any("RERANK: bypassed" in m and "N100" in m for m in msgs)


def test_active_mode_logged_at_startup(base_settings, caplog):
    caplog.set_level("INFO", logger="ai_engine.services.rag.reranker")
    s = _settings_with_rerank(base_settings, enabled="on")
    RagReranker(s, hardware=StubHW("Ryzen 9", 16))
    msgs = [rec.message for rec in caplog.records]
    assert any("RERANK: active" in m for m in msgs)
