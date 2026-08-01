"""Phase 7 router tests (README Exit Gate 7).

Full-set 90% accuracy eval is deferred to Phase 7-B (needs the trained
``router.ftz`` + held-out ``router_eval.jsonl``). These tests lock in the
L1 heuristics and the pluggable L2/L3 behaviour so downstream implementation
can't accidentally regress the routing contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import MagicMock

import pytest

from ai_engine.config.loader import load_settings
from ai_engine.services.rag.contracts import ClientContext, Route
from ai_engine.services.rag.router import RagRouter


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def settings():
    return load_settings()


@pytest.fixture
def bound_ctx():
    """Context with grade + subject → namespace resolves."""
    return ClientContext(session_id="s1", grade="7", subject="science", language="te")


@pytest.fixture
def unbound_ctx():
    """Missing grade/subject → namespace() is None."""
    return ClientContext(session_id="s2", language="te")


@pytest.fixture
def router(settings) -> RagRouter:
    """L1-only router (no L2/L3 wired)."""
    return RagRouter(settings)


# ---------------------------------------------------------------------------
# L1 — heuristics
# ---------------------------------------------------------------------------


def test_too_short_query_clarifies(router, bound_ctx):
    d = router.route("ok", bound_ctx)  # 2 chars < min_query_chars=3
    assert d.route is Route.CLARIFY
    assert d.reason == "heuristic:too_short"


def test_empty_query_clarifies(router, bound_ctx):
    d = router.route("   ", bound_ctx)
    assert d.route is Route.CLARIFY


def test_unbound_namespace_forces_direct(router, unbound_ctx):
    # Even textbook markers must NOT trigger RAG when no namespace is bound.
    d = router.route("please explain chapter 3 of the textbook", unbound_ctx)
    assert d.route is Route.DIRECT
    assert d.reason == "heuristic:unbound_namespace"
    assert d.namespace is None


@pytest.mark.parametrize(
    "greeting",
    [
        "Hi!",
        "hey",
        "hello there",
        "hey",
        "good morning",
        "thanks",
        "thank you",
        "bye",
        # Hindi Latin
        "namaste",
        "dhanyavaad",
        # Telugu Latin
        "vandanam",
        "dhanyavadam",
        # Devanagari
        "नमस्ते",
        "धन्यवाद",
        # Telugu script
        "నమస్తే",
        "ధన్యవాదాలు",
    ],
)
def test_greetings_route_direct(router, bound_ctx, greeting):
    d = router.route(greeting, bound_ctx)
    assert d.route is Route.DIRECT, f"{greeting!r} should be DIRECT (was {d.route})"
    assert d.reason == "heuristic:greeting"


@pytest.mark.parametrize(
    "meta_query",
    [
        "repeat that",
        "say it again",
        "please repeat that",
        "slower",
        "louder",
        "one more time",
        "in telugu",
        "in hindi please",
        "in english",
        "malli cheppu",
        "phir bolo",
        "మళ్ళీ చెప్పు",
    ],
)
def test_meta_routes_direct(router, bound_ctx, meta_query):
    d = router.route(meta_query, bound_ctx)
    assert d.route is Route.DIRECT, f"{meta_query!r} should be DIRECT (was {d.route})"
    assert d.reason == "heuristic:meta"


@pytest.mark.parametrize(
    "textbook_query",
    [
        "what does the textbook say about photosynthesis",
        "explain chapter 3",
        "which page has the diagram",
        "in the textbook, how is glucose made",
        "lesson 5 summary please",
        # Devanagari
        "पाठ 3 का सारांश बताओ",
        "अध्याय के बारे में बताओ",
        # Telugu
        "పాఠం 5 గురించి చెప్పండి",
        "అధ్యాయం సారాంశం",
    ],
)
def test_textbook_markers_route_rag(router, bound_ctx, textbook_query):
    d = router.route(textbook_query, bound_ctx)
    assert d.route is Route.RAG, f"{textbook_query!r} should be RAG (was {d.route})"
    assert d.reason == "heuristic:textbook_marker"
    assert d.namespace == "tg_g7_science"


def test_substantive_question_without_marker_falls_through_L1(router, bound_ctx):
    # No greeting/meta/textbook cues, no L2/L3 wired ⇒ default fallback DIRECT.
    d = router.route("how does a plant make food", bound_ctx)
    assert d.route is Route.DIRECT
    assert d.reason == "fallback:no_layer_confident"


def test_greeting_with_substantive_tail_is_not_a_greeting(router, bound_ctx):
    # "hi what is photosynthesis" must NOT be classified as greeting.
    d = router.route("hi what is photosynthesis", bound_ctx)
    assert d.reason != "heuristic:greeting"


def test_route_decision_carries_latency_and_namespace(router, bound_ctx):
    d = router.route("hey", bound_ctx)
    assert d.latency_ms >= 0.0
    assert d.namespace == "tg_g7_science"


# ---------------------------------------------------------------------------
# L2 — FastText hook
# ---------------------------------------------------------------------------


@dataclass
class StubFastText:
    label: str
    confidence: float

    def predict(self, query: str) -> tuple[str, float]:
        return self.label, self.confidence


def test_L2_textbook_above_threshold_routes_rag(settings, bound_ctx):
    r = RagRouter(settings, fasttext=StubFastText("textbook", 0.91))
    d = r.route("how do leaves work", bound_ctx)  # avoids L1 patterns
    assert d.route is Route.RAG
    assert d.reason.startswith("fasttext:")
    assert d.confidence == pytest.approx(0.91)


def test_L2_general_above_threshold_routes_direct(settings, bound_ctx):
    r = RagRouter(settings, fasttext=StubFastText("general", 0.80))
    d = r.route("how do leaves work", bound_ctx)
    assert d.route is Route.DIRECT
    assert "general" in d.reason


def test_L2_below_threshold_falls_through_to_default(settings, bound_ctx):
    # No L3 wired ⇒ default fallback = DIRECT.
    r = RagRouter(settings, fasttext=StubFastText("textbook", 0.10))
    d = r.route("how do leaves work", bound_ctx)
    assert d.route is Route.DIRECT
    assert d.reason == "fallback:no_layer_confident"


def test_L2_textbook_without_namespace_never_reached(settings, unbound_ctx):
    # L1 unbound-namespace guard fires first — L2 mock must NOT be called.
    ft = MagicMock()
    r = RagRouter(settings, fasttext=ft)
    d = r.route("how do leaves work", unbound_ctx)
    assert d.route is Route.DIRECT
    ft.predict.assert_not_called()


# ---------------------------------------------------------------------------
# L3 — Centroid hook (requires embedder + scorer + namespace)
# ---------------------------------------------------------------------------


class StubEmbedder:
    def __init__(self):
        self.calls = 0

    def encode_query(self, query: str) -> list[float]:
        self.calls += 1
        return [0.1, 0.2, 0.3]


@dataclass
class StubCentroid:
    similarity: float

    def score(self, namespace: str, query_vector) -> float:
        return self.similarity


def test_L3_above_threshold_routes_rag(settings, bound_ctx):
    r = RagRouter(
        settings,
        centroid=StubCentroid(0.60),
        embedder=StubEmbedder(),
    )
    d = r.route("how do leaves work", bound_ctx)
    assert d.route is Route.RAG
    assert d.reason.startswith("centroid:")


def test_L3_below_threshold_routes_direct(settings, bound_ctx):
    r = RagRouter(
        settings,
        centroid=StubCentroid(0.10),
        embedder=StubEmbedder(),
    )
    d = r.route("how do leaves work", bound_ctx)
    assert d.route is Route.DIRECT
    assert d.reason.startswith("centroid:")


def test_L3_skipped_when_no_namespace(settings, unbound_ctx):
    # Unbound context short-circuits at L1 — embedder must never be invoked.
    emb = StubEmbedder()
    r = RagRouter(settings, centroid=StubCentroid(0.99), embedder=emb)
    d = r.route("how do leaves work", unbound_ctx)
    assert d.route is Route.DIRECT
    assert emb.calls == 0


def test_direct_route_never_calls_embedder_or_vector_store(settings, bound_ctx):
    """README §7 milestone assertion: DIRECT path must not touch retrieval."""
    emb = StubEmbedder()
    ft = MagicMock(spec=["predict"])
    # Simulate L2 confidently returning "general" → DIRECT, before L3.
    ft.predict.return_value = ("general", 0.99)
    r = RagRouter(settings, fasttext=ft, centroid=StubCentroid(0.99), embedder=emb)
    d = r.route("hello", bound_ctx)  # L1 greeting fires first — even better
    assert d.route is Route.DIRECT
    assert emb.calls == 0
    ft.predict.assert_not_called()


def test_L2_falls_through_to_L3_when_below_threshold(settings, bound_ctx):
    ft = StubFastText("textbook", 0.10)  # below fasttext_confidence_min
    emb = StubEmbedder()
    r = RagRouter(settings, fasttext=ft, centroid=StubCentroid(0.99), embedder=emb)
    d = r.route("how do leaves work", bound_ctx)
    assert d.route is Route.RAG
    assert d.reason.startswith("centroid:")
    assert emb.calls == 1  # L3 embedded exactly once
