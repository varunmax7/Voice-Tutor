"""Debug REST surface for the RAG orchestrator (README Phase 8 wiring).

Not part of the production consumer contract — Rishanth's Conversation Manager
calls ``get_rag_service().resolve()`` directly, not via HTTP. This route
exists so operators can hit the pipeline from Swagger and eyeball what a
given ``(session_id, query)`` produces.

Mounted under ``/api/v1/rag``.
"""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel, Field

from ai_engine.services.rag import get_rag_service
from ai_engine.services.rag.contracts import RetrievalResult

router = APIRouter(prefix="/api/v1/rag", tags=["rag"])


class ResolveRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    query: str


@router.post("/resolve", response_model=RetrievalResult)
async def resolve(req: ResolveRequest) -> RetrievalResult:
    service = get_rag_service()
    return await service.resolve(req.session_id, req.query)


@router.get("/health")
async def health() -> dict:
    service = get_rag_service()
    return await service.health()
