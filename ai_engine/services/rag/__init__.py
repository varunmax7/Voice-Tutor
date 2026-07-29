"""RAG workstream package.

Public entry point (§2.5) is exposed once Phase 8 lands. Until then only the
frozen contracts (§2) are importable::

    from ai_engine.services.rag.contracts import (
        ClientContext, Route, RouteDecision, Citation, RetrievalResult,
        ScoredChunk, IVectorStore, RAGService,
    )
"""
