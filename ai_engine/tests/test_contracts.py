"""Contract tests for the frozen §2 surface."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ai_engine.services.rag.contracts import (
    PROMPT_VAR_KEYS,
    Citation,
    ClientContext,
    RetrievalResult,
    Route,
    RouteDecision,
    ScoredChunk,
)


def test_default_client_context_has_defaults():
    ctx = ClientContext(session_id="s1")
    assert ctx.active_module == "AskMe"
    assert ctx.language == "te"
    assert ctx.user_role == "student"
    assert ctx.selected_content == ""
    assert ctx.namespace() is None  # missing grade/subject


def test_to_prompt_vars_covers_every_declared_key():
    ctx = ClientContext(session_id="s1")
    vars_ = ctx.to_prompt_vars()
    for k in PROMPT_VAR_KEYS:
        assert k in vars_, f"prompt var {k!r} missing from to_prompt_vars()"
        assert vars_[k] is not None
        assert isinstance(vars_[k], str)


def test_namespace_slugifies_and_lowercases():
    ctx = ClientContext(session_id="s1", grade="Class 7", subject="Science / Biology")
    ns = ctx.namespace()
    assert ns == "tg_gclass_7_science_biology"
    assert ns is not None
    assert " " not in ns and "/" not in ns


def test_namespace_missing_either_field_returns_none():
    assert ClientContext(session_id="s1", grade="7").namespace() is None
    assert ClientContext(session_id="s1", subject="science").namespace() is None


def test_invalid_language_rejects():
    with pytest.raises(ValidationError):
        ClientContext(session_id="s1", language="fr")  # type: ignore[arg-type]


def test_invalid_active_module_rejects():
    with pytest.raises(ValidationError):
        ClientContext(session_id="s1", active_module="Nope")  # type: ignore[arg-type]


def test_citation_field_names_are_frozen():
    # README §2.3: Manya's WS client parses these names verbatim. Any rename
    # is a breaking WebSocket contract change.
    fields = set(Citation.model_fields.keys())
    assert {"textbook", "chapter", "page", "chunk_id", "score"} <= fields


def test_route_decision_confidence_bounded():
    with pytest.raises(ValidationError):
        RouteDecision(route=Route.RAG, confidence=1.5, reason="x", latency_ms=1.0)


def test_retrieval_result_defaults_are_fallback_shaped():
    r = RetrievalResult(route=Route.DIRECT, latency_ms=0.0)
    assert r.context_text == ""
    assert r.citations == []
    assert r.fallback is False  # default; DIRECT sets it explicitly in RAG engine


def test_retrieval_result_stage_timings_non_negative():
    with pytest.raises(ValidationError):
        RetrievalResult(
            route=Route.RAG,
            latency_ms=10.0,
            stage_timings={"embed": -1.0},
        )


def test_scored_chunk_score_bounded():
    ScoredChunk(chunk_id="c1", text="hi", score=0.5)
    with pytest.raises(ValidationError):
        ScoredChunk(chunk_id="c1", text="hi", score=1.5)


def test_client_context_ignores_unknown_input_fields():
    # Consumers may pass through extras from an older client; we don't reject.
    ctx = ClientContext.model_validate(
        {"session_id": "s1", "not_a_field": "x"},
    )
    assert ctx.session_id == "s1"
