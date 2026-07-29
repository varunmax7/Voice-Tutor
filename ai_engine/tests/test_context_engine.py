"""Phase 2 Exit Gate tests for the Context Engine."""

from __future__ import annotations

import asyncio

import pytest

from ai_engine.core.context_engine import BINDABLE_FIELDS, ContextEngine
from ai_engine.services.rag.contracts import ClientContext


@pytest.fixture
def engine() -> ContextEngine:
    return ContextEngine(session_ttl_seconds=60, purge_interval_seconds=30)


async def test_bind_then_get_round_trip(engine: ContextEngine):
    ctx, bound, ignored = await engine.bind(
        "s1",
        {"grade": "7", "subject": "science", "language": "te"},
    )
    assert bound == ["grade", "language", "subject"]
    assert ignored == []
    assert ctx.grade == "7"
    got = await engine.get("s1")
    assert got.grade == "7"
    assert got.subject == "science"


async def test_partial_merge_preserves_prior_fields(engine: ContextEngine):
    await engine.bind("s1", {"grade": "7", "subject": "science"})
    ctx, _, _ = await engine.bind("s1", {"chapter": "Photosynthesis"})
    # README Phase 2.3: partial bind must NOT wipe subject / grade.
    assert ctx.grade == "7"
    assert ctx.subject == "science"
    assert ctx.chapter == "Photosynthesis"


async def test_get_unknown_session_returns_defaults_no_raise(engine: ContextEngine):
    ctx = await engine.get("never-bound")
    assert isinstance(ctx, ClientContext)
    assert ctx.session_id == "never-bound"
    assert ctx.grade is None
    # And the unbound get must NOT insert into the cache (otherwise TTL never evicts).
    assert await engine.size() == 0


async def test_unknown_keys_reported_not_rejected(engine: ContextEngine):
    _, bound, ignored = await engine.bind(
        "s1",
        {"grade": "7", "not_a_field": "x", "another": 42},
    )
    assert bound == ["grade"]
    assert ignored == ["another", "not_a_field"]


async def test_bad_value_for_known_field_raises(engine: ContextEngine):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        await engine.bind("s1", {"language": "fr"})


async def test_to_prompt_vars_never_none(engine: ContextEngine):
    _, _, _ = await engine.bind("s1", {"grade": "7"})
    ctx = await engine.get("s1")
    vars_ = ctx.to_prompt_vars()
    assert all(v is not None and isinstance(v, str) for v in vars_.values())


async def test_ttl_eviction_with_monkeypatched_clock():
    now = {"t": 100.0}
    engine = ContextEngine(
        session_ttl_seconds=10,
        purge_interval_seconds=5,
        clock=lambda: now["t"],
    )
    await engine.bind("s1", {"grade": "7"})
    now["t"] += 5  # still fresh
    assert await engine.purge_expired() == []
    now["t"] += 20  # now stale
    assert await engine.purge_expired() == ["s1"]
    assert await engine.size() == 0


async def test_thousand_bind_unbind_cycles_leave_no_leak(engine: ContextEngine):
    # README Phase 2 tests: 1,000 sequential bind/unbind cycles leave the dict at size 0.
    for i in range(1000):
        sid = f"s{i}"
        await engine.bind(sid, {"grade": "7", "subject": "science"})
        await engine.unbind(sid)
    assert await engine.size() == 0


async def test_unbind_returns_false_for_unknown(engine: ContextEngine):
    assert await engine.unbind("nope") is False


async def test_start_stop_purge_task_is_idempotent(engine: ContextEngine):
    await engine.start()
    await engine.start()  # second call: no-op
    await engine.stop()
    await engine.stop()  # second call: no-op


async def test_purge_loop_actually_evicts():
    # Drive the loop briefly with tight timings to prove it fires on schedule.
    now = {"t": 0.0}
    engine = ContextEngine(
        session_ttl_seconds=1,
        purge_interval_seconds=1,
        clock=lambda: now["t"],
    )
    await engine.bind("s1", {"grade": "7"})
    await engine.start()
    try:
        # Simulate time passing so the entry is now stale.
        now["t"] = 100.0
        # Nudge the loop: wait a hair over one interval of real time.
        await asyncio.sleep(1.2)
        assert await engine.size() == 0
    finally:
        await engine.stop()


def test_bindable_fields_exclude_engine_managed():
    assert "session_id" not in BINDABLE_FIELDS
    assert "updated_at" not in BINDABLE_FIELDS
    assert "grade" in BINDABLE_FIELDS
    assert "subject" in BINDABLE_FIELDS
