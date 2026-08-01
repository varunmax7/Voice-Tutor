"""Cross-encoder reranker with hardware-aware bypass (README Phase 6, EDDS §13.4).

The **bypass decision is resolved once at construction** and logged. A repeated
hardware probe per turn would burn CPU on the exact devices the bypass was
designed to protect. Downstream code sees the same return schema either way
(``list[ScoredChunk]``) — no branch leaks past this module.

Bypass rules (with ``rerank.enabled: auto``):
  * CPU model matches ``rerank.bypass_cpu_patterns`` (e.g. "N100")  → bypass
  * Physical cores < ``rerank.bypass_if_cores_lt``                  → bypass
  * Hardware detector unavailable                                   → bypass
    (README Phase 6.3: the safe failure is slightly worse ranking, never a
    blown latency budget.)

The real ONNX ``bge-reranker-base-int8`` path is intentionally deferred: on
floor hardware auto-bypass is triggered, so the passthrough satisfies the
Sprint 1 cut line (README §5). Turn on with ``rerank.enabled: on`` **after**
the model file has been quantized into place.
"""

from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

from ai_engine.config.loader import RagSettings
from ai_engine.services.rag.contracts import ScoredChunk

log = logging.getLogger(__name__)


@runtime_checkable
class HardwareInfo(Protocol):
    """Minimal surface exposed by Rishanth's ``core/hardware/detector.py``.

    Kept as a Protocol so this workstream compiles and tests green without
    importing his module (README §1.2 consumed-interfaces + null-object rule).
    """

    def cpu_model(self) -> str: ...
    def physical_cores(self) -> int: ...


class RagReranker:
    """Rerank the vector store's top-K down to top-N with a bypass shortcut."""

    def __init__(
        self,
        settings: RagSettings,
        *,
        hardware: HardwareInfo | None = None,
    ) -> None:
        self._settings = settings
        self._top_n = settings.retrieval.top_n
        self._enabled_setting = settings.rerank.enabled
        self._bypass_patterns = tuple(
            p.lower() for p in settings.rerank.bypass_cpu_patterns
        )
        self._min_cores = settings.rerank.bypass_if_cores_lt

        self._bypass, reason = self._decide_bypass(hardware)
        # README Phase 6.4: log the resolution once at startup so operators
        # can grep a single line to confirm which mode the pod came up in.
        log.info(
            "RERANK: %s (%s, top_n=%d)",
            "bypassed" if self._bypass else "active",
            reason,
            self._top_n,
        )

        self._model = None  # loaded lazily only when not bypassed

    # ------------------------------------------------------------------ public

    @property
    def bypassed(self) -> bool:
        """True when this instance is running in passthrough mode."""
        return self._bypass

    def rerank(
        self,
        query: str,
        chunks: list[ScoredChunk],
        *,
        top_n: int | None = None,
    ) -> list[ScoredChunk]:
        """Rerank ``chunks`` for ``query`` and truncate to ``top_n``.

        In bypass mode this is a pure passthrough: return the first ``top_n``
        chunks unchanged. The vector store already returned them in
        similarity order (README Phase 6.5).
        """
        n = top_n if top_n is not None else self._top_n
        if not chunks:
            return []

        if self._bypass:
            return chunks[:n]

        # Real path: the ONNX cross-encoder model is not shipped yet. Auto-
        # bypass covers every floor-hardware profile, so this branch is only
        # entered when an operator has explicitly set ``rerank.enabled: on``.
        # Failing loudly here is the correct behavior — a silent passthrough
        # would mask a config that the operator expects to be running the
        # cross-encoder.
        raise NotImplementedError(
            "rerank.enabled=on requires the bge-reranker-base-int8 ONNX model; "
            "not yet shipped. Set rerank.enabled=off or auto (auto=bypass on "
            "floor hardware)."
        )

    # ------------------------------------------------------------------ internal

    def _decide_bypass(self, hardware: HardwareInfo | None) -> tuple[bool, str]:
        setting = self._enabled_setting
        if setting == "off":
            return True, "cfg=off"
        if setting == "on":
            return False, "cfg=on"

        # auto
        if hardware is None:
            # README Phase 6.3: default-to-bypass when the detector is missing.
            return True, "cfg=auto, hardware_detector=missing"

        try:
            cpu = hardware.cpu_model()
            cores = hardware.physical_cores()
        except Exception as e:  # pragma: no cover — safety net
            log.warning("RERANK: hardware detector raised, defaulting to bypass: %s", e)
            return True, "cfg=auto, hardware_detector=raised"

        cpu_l = (cpu or "").lower()
        for pat in self._bypass_patterns:
            if pat in cpu_l:
                return True, f"cfg=auto, cpu={cpu} matches {pat!r}"

        if cores < self._min_cores:
            return True, f"cfg=auto, cores={cores} < {self._min_cores}"

        return False, f"cfg=auto, cpu={cpu}, cores={cores}"


__all__ = ["HardwareInfo", "RagReranker"]
