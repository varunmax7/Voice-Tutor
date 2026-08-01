"""RAG Router — 3-layer triage (README Phase 7, EDDS §3.1).

Cheapest layer first, each able to terminate:

* **L1 — Heuristics (~1 ms, no model):** short-query CLARIFY; greeting / thanks
  / meta patterns → DIRECT; explicit textbook markers → RAG; missing namespace
  (unbound context) → DIRECT.
* **L2 — FastText supervised classifier (~3 ms):** injected as a
  ``FastTextPredictor`` callable. Missing model ⇒ log WARNING once, degrade
  to L1 + L3 only (README Phase 7 step 2).
* **L3 — Concept centroid cosine (~15 ms):** injected as a ``CentroidScorer``.
  Uses the *same* query vector the RAG engine will reuse — the router never
  embeds twice (README Phase 7 L3).

**Default fallback** when every layer abstains: ``DIRECT``. RAG requires
positive evidence — an unclassified query must never trigger retrieval, or
the fallback logic in EDDS §13.3 gets bypassed.

``route()`` is sync: no I/O, ONNX call is a fast C++ hop. The Conversation
Manager awaits ``resolve()``, which calls this directly.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Protocol, runtime_checkable

from ai_engine.config.loader import RagSettings
from ai_engine.services.rag.contracts import ClientContext, Route, RouteDecision

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# L1 patterns — te + hi + en, script AND Latin transliteration
# ---------------------------------------------------------------------------
#
# Every pattern is anchored / whole-query so "hi" in "hi what is
# photosynthesis" does NOT match the greeting rule (the substantive tail
# means it's a real question). Textbook markers, by contrast, match via
# ``search`` — "which page of chapter 3" should route to RAG regardless of
# surrounding words.

_GREETING_TOKENS = (
    # English
    r"hi",
    r"hii+",
    r"hey",
    r"hello",
    r"good\s+(morning|afternoon|evening|night)",
    r"thanks?(\s+you)?",
    r"thank\s+you",
    r"thx",
    r"ty",
    r"bye",
    r"goodbye",
    r"see\s+you",
    # Common greeting-mates that only make sense inside a greeting.
    r"there",
    r"friend",
    r"buddy",
    r"dost",
    # Hindi (Latin)
    r"namaste",
    r"namaskar",
    r"dhanyavad",
    r"dhanyavaad",
    r"shukriya",
    r"alvida",
    # Telugu (Latin)
    r"dhanyavadam",
    r"dhanyavaadam",
    r"vandanam",
    r"vandanamulu",
    # Hindi (Devanagari)
    r"नमस्ते",
    r"नमस्कार",
    r"धन्यवाद",
    r"शुक्रिया",
    r"अलविदा",
    # Telugu (script)
    r"నమస్తే",
    r"నమస్కారం",
    r"ధన్యవాదాలు",
    r"ధన్యవాదం",
    r"వందనం",
    r"వందనాలు",
)

# Whole-string greeting: one or more greeting tokens, optionally separated by
# spaces / punctuation. Case-insensitive for the Latin side (Devanagari and
# Telugu scripts have no case).
_GREETING_RE = re.compile(
    r"^\s*(?:"
    + r"|".join(_GREETING_TOKENS)
    + r")(?:[\s,!\.\?]+(?:"
    + r"|".join(_GREETING_TOKENS)
    + r"))*[\s,!\.\?]*$",
    re.IGNORECASE | re.UNICODE,
)

_META_PATTERNS = (
    # English
    r"^\s*(please\s+)?(repeat|say)\s+(that|it|again)(\s+again)?[\s\.\?!]*$",
    r"^\s*(say\s+it\s+)?(slower|slowly|louder|again|one\s+more\s+time)[\s\.\?!]*$",
    r"^\s*(please\s+)?in\s+(telugu|hindi|english|తెలుగు|हिंदी)(\s+please)?[\s\.\?!]*$",
    r"^\s*speak\s+(slower|slowly|louder|softer)[\s\.\?!]*$",
    # Hindi (Latin)
    r"^\s*(phir|dobara)\s+(bolo|kaho)[\s\.\?!]*$",
    # Telugu (Latin)
    r"^\s*malli\s+cheppu[\s\.\?!]*$",
    # Hindi / Telugu (script) — "say again"
    r"^\s*फिर\s+से\s+(कहो|बोलो)[\s\.\?!]*$",
    r"^\s*మళ్ళీ\s+చెప్పు[\s\.\?!]*$",
)
_META_RE = re.compile("|".join(_META_PATTERNS), re.IGNORECASE | re.UNICODE)

_TEXTBOOK_MARKERS = (
    # English — anywhere in query
    r"\bin\s+the\s+textbook\b",
    r"\btextbook\b",
    r"\bchapter\s*\d*\b",
    r"\bpage\s*\d*\b",
    r"\blesson\s*\d*\b",
    # Hindi
    r"पाठ",
    r"अध्याय",
    r"पन्ना",
    r"पन्ने",
    r"किताब",
    # Telugu
    r"పాఠం",
    r"అధ్యాయం",
    r"పేజీ",
    r"పుస్తకం",
    r"పాఠ్యపుస్తకం",
)
_TEXTBOOK_RE = re.compile("|".join(_TEXTBOOK_MARKERS), re.IGNORECASE | re.UNICODE)


# ---------------------------------------------------------------------------
# Pluggable L2 / L3 predictor protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class FastTextPredictor(Protocol):
    """L2 classifier surface. Returns ``(label, confidence)``.

    ``label`` is one of ``"textbook" | "general" | "meta"``. Confidence is
    the classifier's own probability, in [0, 1]. The real implementation
    wraps the trained ``router.ftz`` file; tests supply a callable stub.
    """

    def predict(self, query: str) -> tuple[str, float]: ...


@runtime_checkable
class CentroidScorer(Protocol):
    """L3 similarity source. Returns cosine similarity in [0, 1].

    Consumes an already-embedded query vector so we never embed twice per
    turn (README Phase 7 L3). Missing centroid for the namespace ⇒ return
    ``0.0`` (safely below threshold, forcing DIRECT).
    """

    def score(self, namespace: str, query_vector: "list[float]") -> float: ...


@runtime_checkable
class QueryEmbedder(Protocol):
    """Minimal embedder surface the router needs to trigger L3.

    Lets the router skip L3 when no embedder is wired (Phase 3 not landed
    yet) without importing the concrete embedder module.
    """

    def encode_query(self, query: str) -> "list[float]": ...


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------


class RagRouter:
    """3-layer router. All layers pluggable; L1 is always on."""

    def __init__(
        self,
        settings: RagSettings,
        *,
        fasttext: FastTextPredictor | None = None,
        centroid: CentroidScorer | None = None,
        embedder: QueryEmbedder | None = None,
    ) -> None:
        self._settings = settings
        self._min_chars = settings.router.min_query_chars
        self._ft_conf_min = settings.router.fasttext_confidence_min
        self._cent_sim_min = settings.router.centroid_similarity_min
        self._namespace_pattern = settings.namespace.pattern

        self._fasttext = fasttext
        self._centroid = centroid
        self._embedder = embedder

        # README Phase 7 step 2: log missing L2 at startup, not per turn.
        if fasttext is None:
            log.warning(
                "router: fasttext classifier unavailable — degrading to L1%s only",
                " + L3" if centroid is not None else "",
            )
        if centroid is None and embedder is None:
            log.info("router: L3 centroid layer disabled (no scorer/embedder wired)")

    # ------------------------------------------------------------------ public

    def route(self, query: str, ctx: ClientContext) -> RouteDecision:
        """Classify ``query`` into RAG / DIRECT / CLARIFY.

        Never raises. Every branch populates ``latency_ms`` and ``reason`` so
        the RAG engine's structured log has one line of provenance per call.
        """
        started = time.perf_counter()
        namespace = ctx.namespace(self._namespace_pattern)
        stripped = query.strip()

        decision = self._layer1(stripped, namespace, started)
        if decision is not None:
            return decision

        # L2 — FastText
        if self._fasttext is not None:
            decision = self._layer2(stripped, namespace, started)
            if decision is not None:
                return decision

        # L3 — Centroid (requires both a scorer and an embedder + a namespace)
        if self._centroid is not None and self._embedder is not None and namespace is not None:
            decision = self._layer3(stripped, namespace, started)
            if decision is not None:
                return decision

        # Default: no layer produced a confident RAG signal → DIRECT.
        # RAG must be positively asserted; abstention is never a retrieval.
        return self._finish(
            Route.DIRECT,
            confidence=0.0,
            reason="fallback:no_layer_confident",
            namespace=namespace,
            started=started,
        )

    # ------------------------------------------------------------------ layers

    def _layer1(
        self,
        query: str,
        namespace: str | None,
        started: float,
    ) -> RouteDecision | None:
        # Empty / too-short → CLARIFY.
        if len(query) < self._min_chars:
            return self._finish(
                Route.CLARIFY,
                confidence=1.0,
                reason="heuristic:too_short",
                namespace=namespace,
                started=started,
            )

        # No bound grade/subject ⇒ nothing to retrieve from. This wins over
        # a textbook-marker match: without a namespace the vector store has
        # no collection to query anyway.
        if namespace is None:
            return self._finish(
                Route.DIRECT,
                confidence=1.0,
                reason="heuristic:unbound_namespace",
                namespace=None,
                started=started,
            )

        # Explicit textbook markers short-circuit L2/L3 (README Phase 7 L1).
        if _TEXTBOOK_RE.search(query):
            return self._finish(
                Route.RAG,
                confidence=1.0,
                reason="heuristic:textbook_marker",
                namespace=namespace,
                started=started,
            )

        if _GREETING_RE.match(query):
            return self._finish(
                Route.DIRECT,
                confidence=1.0,
                reason="heuristic:greeting",
                namespace=namespace,
                started=started,
            )

        if _META_RE.match(query):
            return self._finish(
                Route.DIRECT,
                confidence=1.0,
                reason="heuristic:meta",
                namespace=namespace,
                started=started,
            )

        return None

    def _layer2(
        self,
        query: str,
        namespace: str | None,
        started: float,
    ) -> RouteDecision | None:
        try:
            label, conf = self._fasttext.predict(query)  # type: ignore[union-attr]
        except Exception as e:  # pragma: no cover — safety net
            log.warning("router: fasttext.predict raised, skipping L2: %s", e)
            return None

        if conf < self._ft_conf_min:
            return None  # fall through to L3

        if label == "textbook" and namespace is not None:
            return self._finish(
                Route.RAG,
                confidence=conf,
                reason=f"fasttext:{conf:.2f}",
                namespace=namespace,
                started=started,
            )
        if label in ("general", "meta"):
            return self._finish(
                Route.DIRECT,
                confidence=conf,
                reason=f"fasttext:{label}:{conf:.2f}",
                namespace=namespace,
                started=started,
            )
        # Unknown label OR textbook-without-namespace → let L3 try.
        return None

    def _layer3(
        self,
        query: str,
        namespace: str,
        started: float,
    ) -> RouteDecision | None:
        try:
            qvec = self._embedder.encode_query(query)  # type: ignore[union-attr]
            sim = self._centroid.score(namespace, qvec)  # type: ignore[union-attr]
        except Exception as e:  # pragma: no cover — safety net
            log.warning("router: L3 embedder/centroid raised, skipping: %s", e)
            return None

        if sim >= self._cent_sim_min:
            return self._finish(
                Route.RAG,
                confidence=float(sim),
                reason=f"centroid:{sim:.2f}",
                namespace=namespace,
                started=started,
            )
        return self._finish(
            Route.DIRECT,
            confidence=float(sim),
            reason=f"centroid:{sim:.2f}",
            namespace=namespace,
            started=started,
        )

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _finish(
        route: Route,
        *,
        confidence: float,
        reason: str,
        namespace: str | None,
        started: float,
    ) -> RouteDecision:
        latency_ms = (time.perf_counter() - started) * 1000.0
        # Clamp confidence to the [0, 1] bound RouteDecision enforces.
        confidence = 0.0 if confidence < 0.0 else 1.0 if confidence > 1.0 else confidence
        return RouteDecision(
            route=route,
            confidence=confidence,
            reason=reason,
            namespace=namespace,
            latency_ms=latency_ms,
        )


__all__ = [
    "CentroidScorer",
    "FastTextPredictor",
    "QueryEmbedder",
    "RagRouter",
]
