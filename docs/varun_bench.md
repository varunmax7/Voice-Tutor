# RAG Latency Bench

- turns: 200
- profile: smoke
- generated: 2026-08-01 20:48:10 IST

## Total latency by route (ms)

| Route | p50 | p95 | p99 | n |
|---|---|---|---|---|
| DIRECT | 0.01 | 0.02 | 0.03 | 120 |
| CLARIFY | — | — | — | 0 |
| RAG | 2.29 | 2.75 | 2.98 | 80 |

## Per-stage latency (ms) — across all routes

| Stage | p50 | p95 | p99 | n |
|---|---|---|---|---|
| context | 0.00 | 0.00 | 0.00 | 200 |
| route | 0.01 | 0.02 | 0.03 | 200 |
| embed | 1.74 | 2.15 | 2.24 | 80 |
| vector | 0.53 | 0.60 | 0.62 | 80 |
| rerank | 0.00 | 0.00 | 0.00 | 80 |
| format | 0.01 | 0.01 | 0.01 | 80 |

## Budget check (README §3)

- RAG p95    = 2.75 ms  (budget ≤ 125 on N100) → PASS
- DIRECT p95 = 0.02 ms  (budget ≤ 8 on N100) → PASS
