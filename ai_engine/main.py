"""FastAPI entry point for the RAG + Context workstream.

Only wires what the workstream owns (README §1.1). Rishanth's Conversation
Manager and Manya's WebSocket routes are mounted by their own modules —
this file does not import them.

Run locally::

    uvicorn ai_engine.main:app --reload
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from ai_engine.api.routes import context as context_routes
from ai_engine.api.routes import rag as rag_routes
from ai_engine.config import get_settings
from ai_engine.core.context_engine import get_engine
from ai_engine.services.rag import get_rag_service

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Validate config immediately — a bad YAML must fail the process at
    # startup, not on the first request (README §0.3 / Phase 1.3).
    settings = get_settings()
    log.info("srishti.rag starting version=%s", settings.version)

    engine = get_engine()
    await engine.start()

    # Warm the RAG pipeline (embedder + vector store) so first turn doesn't
    # eat the ONNX cold-start (README Phase 3.6 + Phase 5.6). Best-effort —
    # a missing model file must not crash the pod; get_rag_service() will
    # surface the failure lazily when the first request lands.
    try:
        service = get_rag_service()
        await service.warmup()
    except Exception:
        log.exception("rag service warmup skipped (missing model?)")

    try:
        yield
    finally:
        await engine.stop()
        log.info("srishti.rag stopped")


app = FastAPI(
    title="SRISHTI SHIKSHA — RAG & Context",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(context_routes.router)
app.include_router(rag_routes.router)


@app.get("/health", tags=["meta"])
async def health() -> dict:
    engine = get_engine()
    return {"status": "ok", "sessions": await engine.size()}
