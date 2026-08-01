"""Router held-out accuracy check (README Exit Gate 7).

Loads ``tests/data/router_eval.jsonl`` — 165 hand-labelled queries HELD OUT
from the FastText training corpus — and asserts the fully-wired router
(L1 + L2 + L3) hits ≥ 90% label accuracy.

Skipped cleanly when the model artefacts aren't present so a fresh checkout
without ``router.ftz`` or ``centroids.npz`` still goes green until those
build steps have run.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from ai_engine.config.loader import load_settings
from ai_engine.services.rag.contracts import ClientContext

_EVAL_PATH = Path(__file__).parent / "data" / "router_eval.jsonl"
_ACCURACY_TARGET = 0.90


def _artifacts_present() -> bool:
    """Router L2 + L3 need router.ftz + centroids.npz + embedder model."""
    s = load_settings()
    return (
        Path(s.router.fasttext_model).is_file()
        and (Path(s.router.fasttext_model).parent / "centroids.npz").is_file()
        and Path(s.embedder.model_path).is_file()
    )


requires_artifacts = pytest.mark.skipif(
    not _artifacts_present(),
    reason=(
        "run `python -m ai_engine.services.rag.ingest.download_embedder`, "
        "`python -m ai_engine.services.rag.ingest.build_index --grade 7 --subject science --rebuild`, "
        "and `python ai_engine/data/router/train_router.py` first"
    ),
)


def _load_eval() -> list[dict]:
    if not _EVAL_PATH.is_file():
        pytest.fail(f"eval file missing: {_EVAL_PATH}")
    rows = []
    for line in _EVAL_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def test_eval_set_has_enough_examples():
    """README Phase 7 step 3: 150 hand-labelled queries."""
    rows = _load_eval()
    assert len(rows) >= 150, f"eval set has {len(rows)} rows; README wants ≥ 150"


@requires_artifacts
def test_router_accuracy_meets_exit_gate_7():
    """The main event: fully-wired router accuracy ≥ 90% on the held-out set."""
    from ai_engine.services.rag import get_rag_service, reset_rag_service_for_tests

    reset_rag_service_for_tests(None)
    service = get_rag_service()
    router = service._router  # noqa: SLF001 — deliberate access for eval

    # Every eval query is asked against a bound (grade 7 science) context.
    # This is the operating condition L2/L3 were trained for.
    ctx = ClientContext(session_id="eval", grade="7", subject="science", language="te")

    rows = _load_eval()
    per_label_total: Counter[str] = Counter()
    per_label_correct: Counter[str] = Counter()
    mistakes: list[tuple[str, str, str, str]] = []

    for row in rows:
        expected = row["label"]
        query = row["query"]
        decision = router.route(query, ctx)
        actual = decision.route.value
        per_label_total[expected] += 1
        if actual == expected:
            per_label_correct[expected] += 1
        else:
            mistakes.append((query, expected, actual, decision.reason))

    total = sum(per_label_total.values())
    correct = sum(per_label_correct.values())
    accuracy = correct / total

    # Human-readable failure diff — the first thing you want to see when a
    # future change regresses the router.
    report = [
        f"router accuracy: {correct}/{total} = {accuracy:.1%} "
        f"(target ≥ {_ACCURACY_TARGET:.0%})",
        "per-label:",
    ]
    for label in sorted(per_label_total):
        c, t = per_label_correct[label], per_label_total[label]
        report.append(f"  {label:8} {c}/{t} = {(c / t):.1%}")
    if mistakes:
        report.append(f"first 10 mistakes (of {len(mistakes)}):")
        for query, expected, actual, reason in mistakes[:10]:
            report.append(f"  {query!r:60s} expected={expected} got={actual} ({reason})")

    assert accuracy >= _ACCURACY_TARGET, "\n".join(report)
