"""FROZEN INTERFACE — the entire public surface of Varun's workstream.

README §2: pure Pydantic v2 + Protocols, zero imports from other project
modules. After the Interface Freeze PR, changes here require discussion,
not a commit.

Consumers (README §1.2):
  * Rishanth's ``core/conversation.py`` calls ``RAGService.resolve()``
  * Rishanth's Prompt Manager reads ``ClientContext.to_prompt_vars()`` and
    the ``context_text`` string produced by ``RetrievalResult``
  * Manya's ``api/websocket.py`` emits ``Citation`` dicts in
    ``server_text_token`` frames — do NOT rename ``textbook``/``chapter``/``page``.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from enum import Enum
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator

# ---------------------------------------------------------------------------
# §2.1 Context
# ---------------------------------------------------------------------------

# The five modules of the tutor (EDDS Ch. 4). Adding a new module here is a
# contract change — coordinate with Rishanth/Manya before extending.
ActiveModule = Literal[
    "AskMe", "LessonPlanner", "Quiz", "StoryGenerator", "FloatingAssistant"
]

# Every key referenced in `core/prompt_manager/templates.yaml` (§2.1) MUST
# be produced by `ClientContext.to_prompt_vars()`. If Rishanth adds a new
# variable to the template, it must be added here in the same PR.
PROMPT_VAR_KEYS: tuple[str, ...] = (
    "grade",
    "subject",
    "chapter",
    "screen_id",
    "user_role",
    "language",
    "active_module",
    "selected_content",
)

_SLUG_STRIP = re.compile(r"[^a-z0-9]+")


def _slugify(v: str) -> str:
    """Lowercase and strip non-alphanumerics so 'Science / Biology' → 'science_biology'."""
    return _SLUG_STRIP.sub("_", v.strip().lower()).strip("_")


class ClientContext(BaseModel):
    """Session view-state cached by the Context Engine (EDDS Ch. 6)."""

    # Allow assignment mutation so ContextEngine can merge partial binds
    # in place without cloning the whole model on every update.
    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    session_id: str
    active_module: ActiveModule = "AskMe"
    subject: str | None = None
    grade: str | None = None
    chapter: str | None = None
    screen_id: str | None = None
    user_role: Literal["student", "teacher"] = "student"
    language: Literal["te", "hi", "en"] = "te"
    selected_content: str = ""
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def to_prompt_vars(self) -> dict[str, str]:
        """Return every key referenced in ``templates.yaml``.

        README §2.1: must never raise, never return ``None``. Missing optional
        values become the empty string. EDDS Ch. 8 requires missing template
        variables to not raise from the prompt compiler.
        """
        return {
            "grade": self.grade or "",
            "subject": self.subject or "",
            "chapter": self.chapter or "",
            "screen_id": self.screen_id or "",
            "user_role": self.user_role,
            "language": self.language,
            "active_module": self.active_module,
            "selected_content": self.selected_content or "",
        }

    def namespace(self, pattern: str = "tg_g{grade}_{subject}") -> str | None:
        """Return the vector-store namespace for this context, or ``None``.

        README §2.1: ``None`` when grade or subject is missing. A ``None``
        namespace means the router can never return ``RAG`` (Phase 7 L1).
        Value is slugified so 'Class 7' → 'class_7' and never leaks a space
        or a slash into the collection name.
        """
        if not self.grade or not self.subject:
            return None
        return pattern.format(
            grade=_slugify(self.grade),
            subject=_slugify(self.subject),
        )


# ---------------------------------------------------------------------------
# §2.2 Routing
# ---------------------------------------------------------------------------


class Route(str, Enum):
    RAG = "rag"          # textbook-grounded → retrieve
    DIRECT = "direct"    # general dialogue → skip retrieval entirely
    CLARIFY = "clarify"  # ambiguous/empty → ask a clarifying question, skip retrieval


class RouteDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    route: Route
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str  # "heuristic:greeting" | "fasttext:0.91" | "centroid:0.44"
    namespace: str | None = None
    latency_ms: float = Field(ge=0.0)


# ---------------------------------------------------------------------------
# §2.3 Retrieval
# ---------------------------------------------------------------------------


class Citation(BaseModel):
    """WebSocket-facing citation (EDDS §14.2). Field names are load-bearing —
    Manya's client parses ``textbook``, ``chapter``, ``page`` verbatim.
    """

    model_config = ConfigDict(extra="forbid")

    textbook: str        # "7th Class Science"
    chapter: str         # "Photosynthesis"
    page: int = Field(ge=0)
    chunk_id: str
    score: float = Field(ge=0.0, le=1.0)


class ScoredChunk(BaseModel):
    """Internal transport between vector store, reranker, and formatter.

    Not part of the WebSocket surface — Manya sees ``Citation`` only.
    ``embedding`` is required for ``IVectorStore.upsert()`` and left empty
    by ``query()`` results (the vector lives in the store, no need to ship
    it back).
    """

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    text: str
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    metadata: dict[str, str | int | float | bool | None] = Field(default_factory=dict)
    embedding: list[float] | None = None


class RetrievalResult(BaseModel):
    """The single value ``RAGService.resolve()`` returns."""

    model_config = ConfigDict(extra="forbid")

    context_text: str = ""     # "" signals fallback — see README §2.4
    citations: list[Citation] = Field(default_factory=list)
    max_score: float = Field(default=0.0, ge=0.0, le=1.0)
    fallback: bool = False     # True when max_score < threshold OR route != RAG
    route: Route
    latency_ms: float = Field(ge=0.0)
    stage_timings: dict[str, float] = Field(default_factory=dict)

    @field_validator("stage_timings")
    @classmethod
    def _non_negative_timings(cls, v: dict[str, float]) -> dict[str, float]:
        bad = {k: t for k, t in v.items() if t < 0}
        if bad:
            raise ValueError(f"stage_timings must be non-negative; got {bad}")
        return v


# ---------------------------------------------------------------------------
# §2.5 Public Protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class IVectorStore(Protocol):
    """Vector store interface (README Phase 5). Chroma + Pinecone implement this."""

    async def upsert(
        self,
        namespace: str,
        chunks: list[ScoredChunk],
    ) -> None: ...

    async def query(
        self,
        namespace: str,
        vector: "list[float]",
        top_k: int,
    ) -> list[ScoredChunk]: ...

    async def list_namespaces(self) -> list[str]: ...

    async def health(self) -> dict: ...


@runtime_checkable
class RAGService(Protocol):
    """The ONLY method the Conversation Manager calls (README §2.5).

    ``resolve()`` MUST NEVER raise — all failures return a ``RetrievalResult``
    with ``fallback=True`` and a logged warning. A RAG failure degrades the
    answer, never breaks the voice loop.
    """

    async def resolve(self, session_id: str, query: str) -> RetrievalResult: ...

    async def warmup(self) -> None: ...

    async def health(self) -> dict: ...


__all__ = [
    "ActiveModule",
    "Citation",
    "ClientContext",
    "IVectorStore",
    "PROMPT_VAR_KEYS",
    "RAGService",
    "RetrievalResult",
    "Route",
    "RouteDecision",
    "ScoredChunk",
]
