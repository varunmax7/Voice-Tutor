"""RAG latency benchmark (README Phase 9.3, Exit Gate 9).

Runs a mix of 60% general / 40% textbook queries through the real pipeline
and reports p50 / p95 / p99 per stage per route. Not a pytest — invoke
directly::

    python -m ai_engine.tests.bench_rag_latency
    python -m ai_engine.tests.bench_rag_latency --turns 500 --profile n100

Prerequisites (skips with a clear message otherwise):
  * ``download_embedder`` has been run
  * ``build_index --grade 7 --subject science`` has been run

Writes a Markdown summary to ``docs/varun_bench.md`` so the run leaves a
diff behind (README Phase 9.3).
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import resource
import statistics
import sys
import time
from pathlib import Path

from ai_engine.config.loader import load_settings
from ai_engine.services.rag import get_rag_service, reset_rag_service_for_tests

# ~30/20 = 60/40 general vs textbook. Realistic voice-tutor mix per EDDS §1.2.
_GENERAL = [
    "hello", "hi there", "namaste", "vandanam", "thanks",
    "repeat that please", "in telugu please", "one more time",
    "who are you", "what is the time", "how are you today",
    "tell me a joke", "sing a song", "goodbye", "see you later",
    "hmm", "okay", "yes", "no thank you", "not sure",
    "cool", "great", "awesome", "not really", "maybe later",
    "what should I do", "help me", "start over", "reset", "clear",
]
_TEXTBOOK = [
    "explain chapter 3 of the textbook",
    "what does the textbook say about photosynthesis",
    "how do plants make food from sunlight",
    "what are the raw materials for photosynthesis",
    "why do plants appear green",
    "what is chlorophyll",
    "where does photosynthesis happen",
    "what is the equation for photosynthesis",
    "how is starch stored in plants",
    "what happens in the light-dependent reactions",
    "which page has the photosynthesis diagram",
    "what factors affect the rate of photosynthesis",
    "explain the Calvin cycle simply",
    "why is oxygen released during photosynthesis",
    "how do plants absorb water from the soil",
    "what is the role of stomata",
    "compare autotrophs and heterotrophs",
    "how does light intensity affect photosynthesis",
    "why is photosynthesis important for the food chain",
    "what is the difference between chloroplast and chlorophyll",
]


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = max(0, min(len(xs) - 1, int(round((p / 100.0) * (len(xs) - 1)))))
    return xs[k]


def _fmt_row(name: str, xs: list[float]) -> str:
    if not xs:
        return f"| {name} | — | — | — | 0 |"
    return (
        f"| {name} | {_pct(xs, 50):.2f} | {_pct(xs, 95):.2f} | "
        f"{_pct(xs, 99):.2f} | {len(xs)} |"
    )


def _prereq_missing() -> str | None:
    s = load_settings()
    if not Path(s.embedder.model_path).is_file():
        return "embedder model not downloaded — run download_embedder first"
    chroma = Path(s.vector_store.chroma.path)
    if not chroma.is_dir() or not any(chroma.iterdir()):
        return "Chroma index empty — run build_index --rebuild first"
    return None


async def _run(turns: int, profile: str) -> dict:
    reset_rag_service_for_tests(None)  # ensure a fresh singleton for the bench
    service = get_rag_service()
    await service.warmup()

    # Bind a real context so RAG-route queries have a namespace.
    from ai_engine.core.context_engine import get_engine
    await get_engine().bind("bench", {"grade": "7", "subject": "science"})

    # Mix queries in a stable pattern so the p95 is comparable across runs.
    picks: list[tuple[str, bool]] = []
    for i in range(turns):
        if i % 5 < 3:
            picks.append((_GENERAL[i % len(_GENERAL)], False))
        else:
            picks.append((_TEXTBOOK[i % len(_TEXTBOOK)], True))

    totals: dict[str, list[float]] = {"DIRECT": [], "CLARIFY": [], "RAG": []}
    per_stage: dict[str, list[float]] = {
        "context": [], "route": [], "embed": [], "vector": [], "rerank": [], "format": [],
    }

    for query, _ in picks:
        result = await service.resolve("bench", query)
        route = result.route.value.upper()
        totals[route].append(result.latency_ms)
        for stage, val in result.stage_timings.items():
            if stage in per_stage:
                per_stage[stage].append(val)

    return {
        "turns": turns,
        "profile": profile,
        "totals": totals,
        "stages": per_stage,
    }


def _write_report(out: Path, data: dict) -> None:
    lines = [
        "# RAG Latency Bench",
        "",
        f"- turns: {data['turns']}",
        f"- profile: {data['profile']}",
        f"- generated: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}",
        "",
        "## Total latency by route (ms)",
        "",
        "| Route | p50 | p95 | p99 | n |",
        "|---|---|---|---|---|",
    ]
    for route, xs in data["totals"].items():
        lines.append(_fmt_row(route, xs))

    lines += [
        "",
        "## Per-stage latency (ms) — across all routes",
        "",
        "| Stage | p50 | p95 | p99 | n |",
        "|---|---|---|---|---|",
    ]
    for stage, xs in data["stages"].items():
        lines.append(_fmt_row(stage, xs))

    lines += [
        "",
        "## Budget check (README §3)",
        "",
    ]
    n100_rag = 125
    n100_direct = 8
    rag_p95 = _pct(data["totals"]["RAG"], 95)
    dir_p95 = _pct(data["totals"]["DIRECT"], 95)
    lines.append(
        f"- RAG p95    = {rag_p95:.2f} ms  (budget ≤ {n100_rag} on N100) "
        f"→ {'PASS' if rag_p95 <= n100_rag else 'FAIL'}"
    )
    lines.append(
        f"- DIRECT p95 = {dir_p95:.2f} ms  (budget ≤ {n100_direct} on N100) "
        f"→ {'PASS' if dir_p95 <= n100_direct else 'FAIL'}"
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _rss_mb() -> float:
    """Resident-set size in MB. macOS reports bytes, Linux reports KB."""
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024 * 1024) if sys.platform == "darwin" else raw / 1024


async def _soak(turns: int, sample_every: int, profile: str) -> dict:
    """1,000-turn soak loop with RSS samples (README Exit Gate 9, EDDS Ch. 22).

    Growth ≤ ``max_growth_mb`` after warmup ⇒ pass. Real leaks in the
    context dict or ONNX session compound linearly; a flat trace is the
    signal that neither is holding references it shouldn't.
    """
    reset_rag_service_for_tests(None)
    service = get_rag_service()
    await service.warmup()

    from ai_engine.core.context_engine import get_engine
    engine = get_engine()

    mix = _GENERAL + _TEXTBOOK
    samples: list[tuple[int, float]] = []

    # Warmup 20 turns before the baseline sample — first-inference caches
    # and Python's small-object arenas settle in the first few turns.
    for i in range(20):
        await engine.bind(f"warm-{i}", {"grade": "7", "subject": "science"})
        await service.resolve(f"warm-{i}", mix[i % len(mix)])

    gc.collect()
    baseline = _rss_mb()
    samples.append((0, baseline))

    for i in range(turns):
        sid = f"soak-{i % 128}"  # cycle a small ID pool so bind/unbind churn is realistic
        if i % 3 == 0:
            await engine.bind(sid, {"grade": "7", "subject": "science"})
        await service.resolve(sid, mix[i % len(mix)])
        if (i + 1) % sample_every == 0:
            gc.collect()
            samples.append((i + 1, _rss_mb()))

    growth_mb = samples[-1][1] - baseline
    return {
        "profile": profile,
        "turns": turns,
        "baseline_mb": baseline,
        "final_mb": samples[-1][1],
        "growth_mb": growth_mb,
        "samples": samples,
    }


def _write_soak_report(out: Path, data: dict) -> None:
    lines = [
        "# RAG Soak Test — memory stability",
        "",
        f"- profile: {data['profile']}",
        f"- turns: {data['turns']}",
        f"- baseline RSS: {data['baseline_mb']:.1f} MB",
        f"- final RSS:    {data['final_mb']:.1f} MB",
        f"- growth:       {data['growth_mb']:+.1f} MB",
        "",
        "## RSS samples",
        "",
        "| turn | RSS (MB) |",
        "|---|---|",
    ]
    for turn, rss in data["samples"]:
        lines.append(f"| {turn} | {rss:.1f} |")
    lines += [
        "",
        "## Verdict",
        "",
    ]
    threshold = 20.0
    verdict = "PASS" if data["growth_mb"] <= threshold else "FAIL"
    lines.append(f"Growth {data['growth_mb']:+.1f} MB vs threshold ≤ {threshold} MB → **{verdict}**")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--turns", type=int, default=200)
    p.add_argument("--profile", default="dev", help="Label for the report (e.g. n100, i5, dev)")
    p.add_argument("--out", default="docs/varun_bench.md")
    p.add_argument("--soak", action="store_true",
                   help="Run the 1000-turn memory-soak loop and write a separate report.")
    p.add_argument("--soak-out", default="docs/varun_soak.md")
    p.add_argument("--soak-turns", type=int, default=1000)
    p.add_argument("--soak-sample-every", type=int, default=50)
    args = p.parse_args(argv)

    missing = _prereq_missing()
    if missing:
        print(f"SKIP: {missing}", file=sys.stderr)
        return 0

    if args.soak:
        soak = asyncio.run(_soak(args.soak_turns, args.soak_sample_every, args.profile))
        _write_soak_report(Path(args.soak_out), soak)
        print(
            f"OK  soak wrote {args.soak_out}  "
            f"baseline={soak['baseline_mb']:.1f}MB  final={soak['final_mb']:.1f}MB  "
            f"growth={soak['growth_mb']:+.1f}MB"
        )
        return 0

    data = asyncio.run(_run(args.turns, args.profile))
    out = Path(args.out)
    _write_report(out, data)

    print(f"OK  wrote {out}")
    for route, xs in data["totals"].items():
        if xs:
            print(f"  {route:8}  p50={_pct(xs, 50):6.2f}  p95={_pct(xs, 95):6.2f}  "
                  f"p99={_pct(xs, 99):6.2f}  n={len(xs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
