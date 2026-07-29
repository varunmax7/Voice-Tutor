"""HTTP-level tests for POST/GET/DELETE /api/v1/context (EDDS §14.1)."""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from ai_engine.api.routes.context import _engine_dep
from ai_engine.core.context_engine import ContextEngine
from ai_engine.main import app


@pytest.fixture
def engine() -> ContextEngine:
    # Short TTL so the singleton behavior is bounded within the test.
    return ContextEngine(session_ttl_seconds=60, purge_interval_seconds=30)


@pytest.fixture
async def client(engine: ContextEngine):
    # Override the dependency so tests get a fresh engine and don't leak
    # state across cases (autouse conftest resets the module singleton too).
    app.dependency_overrides[_engine_dep] = lambda: engine
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac, engine
    app.dependency_overrides.pop(_engine_dep, None)


async def test_bind_returns_specified_response_shape(client):
    ac, _engine = client
    r = await ac.post(
        "/api/v1/context/bind",
        json={
            "session_id": "s1",
            "metadata": {
                "grade": "7",
                "subject": "science",
                "language": "te",
                "not_a_field": "x",
            },
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    # README Phase 2.6 / EDDS §14.1: response shape.
    assert body["session_id"] == "s1"
    assert body["bound_context_keys"] == ["grade", "language", "subject"]
    assert body["ignored_keys"] == ["not_a_field"]
    assert body["namespace"] == "tg_g7_science"
    assert body["context"]["grade"] == "7"


async def test_unknown_metadata_key_does_not_422(client):
    ac, _engine = client
    r = await ac.post(
        "/api/v1/context/bind",
        json={"session_id": "s2", "metadata": {"totally": "unknown"}},
    )
    # README Phase 2.7: unknown keys never 422 the client.
    assert r.status_code == 200, r.text
    assert r.json()["ignored_keys"] == ["totally"]


async def test_invalid_language_value_returns_400(client):
    ac, _engine = client
    r = await ac.post(
        "/api/v1/context/bind",
        json={"session_id": "s3", "metadata": {"language": "fr"}},
    )
    assert r.status_code == 400
    assert "invalid" in r.json()["detail"]["message"].lower()


async def test_get_unknown_returns_defaults(client):
    ac, _engine = client
    r = await ac.get("/api/v1/context/never")
    assert r.status_code == 200
    body = r.json()
    assert body["session_id"] == "never"
    assert body["grade"] is None
    assert body["language"] == "te"


async def test_delete_returns_existed_flag(client):
    ac, engine = client
    await engine.bind("s4", {"grade": "7"})
    r = await ac.delete("/api/v1/context/s4")
    assert r.status_code == 200
    assert r.json() == {"session_id": "s4", "existed": True}
    r2 = await ac.delete("/api/v1/context/s4")
    assert r2.json()["existed"] is False


async def test_health_endpoint(client):
    ac, _engine = client
    r = await ac.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
