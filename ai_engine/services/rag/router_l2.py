"""FastText L2 classifier wrapper for the router (README Phase 7 L2).

Isolated in its own module so the rest of the workstream imports cleanly
without a ``fasttext`` dependency — an operator without the ``router-l2``
extra installed still gets a working router (L1 + L3 only).

``fasttext-wheel`` 0.9.2 is incompatible with numpy 2.x: its ``.predict()``
wrapper calls ``np.array(probs, copy=False)`` which raises in numpy 2. We
patch ``fasttext.FastText.np.array`` on import to accept ``copy=False``
gracefully. When fasttext-wheel ships a numpy-2 fix, delete the shim.
"""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)


def _install_numpy2_shim() -> None:
    """Make ``fasttext-wheel`` 0.9.2's ``.predict()`` work under numpy ≥ 2.0."""
    import numpy as np
    import fasttext.FastText as ft  # noqa: N813

    _orig = np.array

    def _patched(obj, dtype=None, copy=None, **kw):
        if copy is False:
            return np.asarray(obj, dtype=dtype)
        if copy is None:
            return _orig(obj, dtype=dtype, **kw)
        return _orig(obj, dtype=dtype, copy=copy, **kw)

    ft.np.array = _patched  # type: ignore[attr-defined]


class FastTextL2:
    """Router L2 supervised classifier.

    Implements the router's ``FastTextPredictor`` protocol
    (``predict(query) -> (label, confidence)``). Labels are one of
    ``"textbook" | "general" | "meta"``.
    """

    def __init__(self, model_path: str | Path) -> None:
        p = Path(model_path)
        if not p.is_file():
            raise FileNotFoundError(f"router.ftz not found at {p}")

        try:
            _install_numpy2_shim()
            import fasttext
        except ImportError as e:
            raise RuntimeError(
                "fasttext-wheel is not installed. "
                'Run `pip install -e ".[router-l2]"`.'
            ) from e

        self._model = fasttext.load_model(str(p))
        log.info("router L2 fasttext loaded from %s", p)

    def predict(self, query: str) -> tuple[str, float]:
        text = (query or "").replace("\n", " ").strip()
        if not text:
            return "general", 0.0
        labels, probs = self._model.predict(text, k=1)
        label = labels[0].replace("__label__", "")
        return label, float(probs[0])


def try_load(model_path: str | Path) -> "FastTextL2 | None":
    """Return an ``FastTextL2`` if the model file is present, else ``None``.

    Never raises — the router already handles a missing L2 by degrading to
    L1 + L3 (README Phase 7 step 2).
    """
    try:
        return FastTextL2(model_path)
    except FileNotFoundError:
        log.info("router L2 disabled: %s not present", model_path)
        return None
    except Exception:
        log.exception("router L2 load failed — degrading to L1 + L3")
        return None


__all__ = ["FastTextL2", "try_load"]
