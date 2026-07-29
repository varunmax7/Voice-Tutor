"""Context Engine — in-RAM session view-state cache (EDDS Ch. 6, README Phase 2).

Consumers: Conversation Manager, Prompt Manager.

Contract summary (README §2.1, §6.4):
  * ``get()`` on an unknown session returns a **default** ``ClientContext``,
    not ``None`` and not an exception.
  * Partial binds MERGE into existing state — a ``LessonPlanner`` sending only
    ``{chapter}`` must not wipe ``subject`` / ``grade``.
  * A background purge task evicts sessions idle longer than
    ``context.session_ttl_seconds``, running every
    ``context.purge_interval_seconds``. Cancels cleanly on shutdown.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from ai_engine.services.rag.contracts import ClientContext

log = logging.getLogger(__name__)

# Fields the client may set via POST /context/bind. `session_id` is the
# lookup key and `updated_at` is stamped by the engine — neither is client-writable.
BINDABLE_FIELDS: frozenset[str] = frozenset(
    ClientContext.model_fields.keys() - {"session_id", "updated_at"}
)


class ContextEngine:
    """Async-safe per-session context cache with TTL eviction."""

    def __init__(
        self,
        *,
        session_ttl_seconds: int,
        purge_interval_seconds: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        # Monotonic clock is used for TTL because it never goes backwards; a
        # separate wall-clock stamp is written into ClientContext.updated_at
        # so the value is meaningful to humans / logs.
        if session_ttl_seconds <= 0:
            raise ValueError("session_ttl_seconds must be positive")
        if purge_interval_seconds <= 0:
            raise ValueError("purge_interval_seconds must be positive")

        self._ttl = session_ttl_seconds
        self._purge_interval = purge_interval_seconds
        self._clock = clock

        self._sessions: dict[str, ClientContext] = {}
        self._last_seen: dict[str, float] = {}
        self._lock = asyncio.Lock()
        self._purge_task: asyncio.Task[None] | None = None
        self._stopped = asyncio.Event()

    # ------------------------------------------------------------------ API

    async def bind(
        self,
        session_id: str,
        metadata: dict[str, Any],
    ) -> tuple[ClientContext, list[str], list[str]]:
        """Merge ``metadata`` into the session's context.

        Returns ``(context, bound_keys, ignored_keys)`` — matches the shape
        required by ``POST /api/v1/context/bind`` (README Phase 2.6, §14.1).

        * Only fields in ``BINDABLE_FIELDS`` are applied.
        * Unknown keys go into ``ignored_keys`` — never 422 the client
          (README Phase 2.7).
        * Partial merge: only the keys present in ``metadata`` are updated;
          existing fields are preserved (README Phase 2.3).
        """
        if not session_id:
            raise ValueError("session_id must be non-empty")

        bindable, ignored = _split_metadata(metadata)

        async with self._lock:
            existing = self._sessions.get(session_id)
            if existing is None:
                # Build a fresh context — validated once so bad values
                # (e.g. language="fr") reject at bind time, not at prompt time.
                base: dict[str, Any] = {"session_id": session_id, **bindable}
                ctx = ClientContext.model_validate(base)
            else:
                # Merge. validate_assignment=True on ClientContext means each
                # setattr revalidates that single field, so bad values still reject.
                ctx = existing
                for k, v in bindable.items():
                    setattr(ctx, k, v)
                ctx.updated_at = datetime.now(timezone.utc)

            self._sessions[session_id] = ctx
            self._last_seen[session_id] = self._clock()

        bound_keys = sorted(bindable.keys())
        log.debug(
            "context.bind session=%s bound=%s ignored=%s",
            session_id, bound_keys, ignored,
        )
        return ctx, bound_keys, ignored

    async def get(self, session_id: str) -> ClientContext:
        """Return the session's context, or a fresh default one if unknown.

        README §2.1 / §6.4: never ``None``, never raises. Unknown sessions
        return a defaulted ``ClientContext`` and are logged at DEBUG.
        """
        async with self._lock:
            ctx = self._sessions.get(session_id)
            if ctx is not None:
                self._last_seen[session_id] = self._clock()
                return ctx

        log.debug("context.get session=%s not_found -> defaults", session_id)
        # Do NOT insert the default into the cache — an unbound `get` should
        # not create a session, otherwise the TTL purge would never evict it.
        return ClientContext(session_id=session_id)

    async def unbind(self, session_id: str) -> bool:
        """Drop a session. Returns True if it existed."""
        async with self._lock:
            existed = self._sessions.pop(session_id, None) is not None
            self._last_seen.pop(session_id, None)
        if existed:
            log.debug("context.unbind session=%s", session_id)
        return existed

    async def purge_expired(self) -> list[str]:
        """Evict sessions idle longer than the TTL. Returns evicted IDs."""
        now = self._clock()
        evicted: list[str] = []
        async with self._lock:
            for sid, last in list(self._last_seen.items()):
                if now - last > self._ttl:
                    self._sessions.pop(sid, None)
                    self._last_seen.pop(sid, None)
                    evicted.append(sid)
        if evicted:
            log.info("context.purge evicted=%d sessions", len(evicted))
        return evicted

    async def size(self) -> int:
        async with self._lock:
            return len(self._sessions)

    # ---------------------------------------------------------- lifecycle

    async def start(self) -> None:
        """Kick off the background purge sweep. Idempotent."""
        if self._purge_task is not None and not self._purge_task.done():
            return
        self._stopped.clear()
        self._purge_task = asyncio.create_task(self._purge_loop(), name="context-purge")
        log.info(
            "context.start ttl=%ds interval=%ds",
            self._ttl, self._purge_interval,
        )

    async def stop(self) -> None:
        """Cancel the purge task and wait for it to exit. Idempotent."""
        self._stopped.set()
        task = self._purge_task
        if task is None:
            return
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):  # noqa: BLE001
            # A well-behaved purge loop swallows CancelledError; but if it
            # crashed for another reason we still want shutdown to complete.
            pass
        self._purge_task = None

    async def _purge_loop(self) -> None:
        try:
            while not self._stopped.is_set():
                # Use wait_for so cancellation during the sleep exits promptly.
                try:
                    await asyncio.wait_for(
                        self._stopped.wait(),
                        timeout=self._purge_interval,
                    )
                except asyncio.TimeoutError:
                    pass
                if self._stopped.is_set():
                    break
                try:
                    await self.purge_expired()
                except Exception:
                    # A purge failure must never take down the process.
                    log.exception("context.purge sweep failed")
        except asyncio.CancelledError:
            raise


# --------------------------------------------------------------------------- helpers


def _split_metadata(
    metadata: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Partition ``metadata`` into bindable fields and ignored keys."""
    bindable: dict[str, Any] = {}
    ignored: list[str] = []
    for k, v in metadata.items():
        if k in BINDABLE_FIELDS and v is not None:
            bindable[k] = v
        else:
            ignored.append(k)
    return bindable, sorted(ignored)


__all__ = ["BINDABLE_FIELDS", "ContextEngine", "get_engine", "reset_engine_for_tests"]


# --------------------------------------------------------------------------- singleton

_engine: ContextEngine | None = None


def get_engine() -> ContextEngine:
    """Return the process-wide ContextEngine, constructing it from config on first use."""
    global _engine
    if _engine is None:
        from ai_engine.config import get_settings

        s = get_settings()
        _engine = ContextEngine(
            session_ttl_seconds=s.context.session_ttl_seconds,
            purge_interval_seconds=s.context.purge_interval_seconds,
        )
    return _engine


def reset_engine_for_tests(engine: ContextEngine | None = None) -> None:
    """Test-only hook to swap the singleton (e.g. shorten TTL in a test)."""
    global _engine
    _engine = engine


def _revalidate_bindable() -> None:
    """Guard against future contract drift.

    If someone adds a field to ``ClientContext`` and forgets to update the
    REST layer's docs, the field silently starts accepting new values. This
    helper (invoked by tests) surfaces the diff so it becomes a real defect.
    """
    current = frozenset(ClientContext.model_fields.keys() - {"session_id", "updated_at"})
    if current != BINDABLE_FIELDS:
        raise AssertionError(
            f"ClientContext fields drifted from BINDABLE_FIELDS: "
            f"added={current - BINDABLE_FIELDS}, removed={BINDABLE_FIELDS - current}"
        )


# Turn contract drift into a startup error.
_revalidate_bindable()
