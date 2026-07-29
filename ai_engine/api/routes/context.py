"""REST routes for the Context Engine (EDDS §14.1, README Phase 2.6).

Mounted at ``/api/v1/context`` by ``ai_engine.main``.

Contract (README Phase 2.7): unknown keys are ignored and reported back in
``ignored_keys``. Never 422 the client for extra fields.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ai_engine.core.context_engine import ContextEngine, get_engine
from ai_engine.services.rag.contracts import ClientContext

router = APIRouter(prefix="/api/v1/context", tags=["context"])


class BindRequest(BaseModel):
    # extra="allow" so unknown metadata reaches the engine and lands in
    # `ignored_keys` — Pydantic doesn't reject it before we can log it.
    model_config = ConfigDict(extra="allow")

    session_id: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class BindResponse(BaseModel):
    session_id: str
    bound_context_keys: list[str]
    ignored_keys: list[str]
    namespace: str | None
    context: ClientContext


class UnbindResponse(BaseModel):
    session_id: str
    existed: bool


def _engine_dep() -> ContextEngine:
    # Indirection so tests can override via ``app.dependency_overrides``.
    return get_engine()


@router.post("/bind", response_model=BindResponse, status_code=status.HTTP_200_OK)
async def bind_context(
    req: BindRequest,
    engine: ContextEngine = Depends(_engine_dep),
) -> BindResponse:
    try:
        ctx, bound, ignored = await engine.bind(req.session_id, req.metadata)
    except ValidationError as e:
        # Bad *values* for known fields (e.g. language="fr") should tell the
        # client what was wrong, but must not include unknown-key rejects.
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"message": "invalid context field value(s)", "errors": e.errors()},
        ) from e
    return BindResponse(
        session_id=req.session_id,
        bound_context_keys=bound,
        ignored_keys=ignored,
        namespace=ctx.namespace(),
        context=ctx,
    )


@router.get("/{session_id}", response_model=ClientContext)
async def get_context(
    session_id: str,
    engine: ContextEngine = Depends(_engine_dep),
) -> ClientContext:
    return await engine.get(session_id)


@router.delete("/{session_id}", response_model=UnbindResponse)
async def unbind_context(
    session_id: str,
    engine: ContextEngine = Depends(_engine_dep),
) -> UnbindResponse:
    existed = await engine.unbind(session_id)
    return UnbindResponse(session_id=session_id, existed=existed)
