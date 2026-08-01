# Varun's Workstream — Integration Guide

Handoff notes for **Rishanth** (Conversation Manager + Prompt Manager) and
**Manya** (WebSocket layer). Everything below is stable public surface;
internals may change.

---

## For Rishanth — one import, one await

```python
from ai_engine.services.rag import get_rag_service

service = get_rag_service()          # singleton; cheap after first call
result = await service.resolve(session_id, query)

if result.fallback:
    # RAG had nothing to add — use the default tutor prompt path.
    context_text = ""
else:
    context_text = result.context_text   # already §2.4-formatted with citations
```

- **`resolve()` never raises.** Every failure returns `RetrievalResult(fallback=True)` with a logged warning. Do not wrap in try/except — you'll just mask errors that belong in the RAG log.
- **`result.context_text`** goes directly into `{rag_context}` in `templates.yaml`. No post-processing needed.
- **`result.citations`** flow to Manya's WS layer (see below). Do not filter them — they've already been aligned with the surviving chunks after truncation.
- **`await service.warmup()`** is called from `main.py`'s FastAPI lifespan. If you're running outside FastAPI (tests, one-shot scripts), call it once before the first `resolve()`.

### The `ClientContext` contract for the Prompt Manager

```python
ctx = await context_engine.get(session_id)   # never None, never raises
prompt_vars = ctx.to_prompt_vars()           # dict[str, str], every key non-None
```

`to_prompt_vars()` produces every key referenced in `templates.yaml`:
`grade, subject, chapter, screen_id, user_role, language, active_module,
selected_content`. Missing optional values become the empty string — the
prompt compiler must never see `None`.

If you add a new placeholder to `templates.yaml`, update
`PROMPT_VAR_KEYS` in `services/rag/contracts.py` in the same PR.

---

## For Manya — Citation dict shape for `server_text_token` frames

```python
# result.citations is a list[Citation]. Emit each verbatim:
for cite in result.citations:
    ws.send_json({
        "type": "citation",
        "textbook":  cite.textbook,   # "7th Class Science"
        "chapter":   cite.chapter,    # "Photosynthesis"
        "page":      cite.page,       # int, e.g. 43
        "chunk_id":  cite.chunk_id,   # opaque 16-char id (sha1 prefix)
        "score":     cite.score,      # float in [0, 1]
    })
```

**Do not rename these keys.** They match EDDS §14.2. The client parses them
positionally.

If `result.fallback is True`, `result.citations` is `[]` — do not emit
citation frames on fallback turns.

---

## Config knobs (`ai_engine/config/rag.yaml`)

| Key | Default | What it does |
|---|---|---|
| `retrieval.top_k` | 12 | How many chunks the vector store returns before reranking |
| `retrieval.top_n` | 4 | How many chunks survive reranking and appear in the prompt |
| `retrieval.similarity_threshold` | 0.50 | Below max score → fallback (EDDS §13.3) |
| `retrieval.max_context_chars` | 1800 | Hard cap on the emitted `context_text` |
| `chunking.target_tokens` | 400 | Chunk size in embedder tokens |
| `chunking.overlap_tokens` | 80 | Window overlap |
| `router.min_query_chars` | 3 | Below this → CLARIFY |
| `router.fasttext_confidence_min` | 0.65 | L2 threshold |
| `router.centroid_similarity_min` | 0.45 | L3 threshold |
| `rerank.enabled` | auto | `auto` \| `on` \| `off`. `auto` bypasses on N100-class CPUs. |
| `context.session_ttl_seconds` | 1800 | Idle session eviction age |
| `timeout_ms` | 300 | Whole-call timeout for `resolve()` |

Every value must be edited in the YAML — no `.py` overrides (README §0.3).

---

## Building the index (dev-only, run once per corpus revision)

```bash
# 1. Fetch + int8-quantize the embedder ONNX (one-time, ~470 MB download, 118 MB output)
pip install -e ".[embed-build]"
python -m ai_engine.services.rag.ingest.download_embedder

# 2. Ingest a corpus into a namespace
python -m ai_engine.services.rag.ingest.build_index --grade 7 --subject science --rebuild
```

Corpus layout: `ai_engine/data/corpus/{grade}/{subject}/*.jsonl`, one page per line:

```json
{"textbook": "7th Class Science", "chapter": "Photosynthesis", "page": 43, "text": "...", "lang": "en"}
```

`build_index` also updates `data/router/centroids.npz` — the router L3
layer's backing data. Rebuild after every corpus change or the centroid
drifts.

---

## Debug REST surface (Swagger at `/docs`)

Not for production consumption — Rishanth uses the Python singleton — but
handy for eyeballing:

| Verb | Path | Purpose |
|---|---|---|
| POST | `/api/v1/context/bind` | Bind grade/subject/chapter to a session |
| GET  | `/api/v1/context/{session_id}` | Read current context |
| DEL  | `/api/v1/context/{session_id}` | Explicit unbind |
| POST | `/api/v1/rag/resolve` | End-to-end pipeline: route → embed → search → format |
| GET  | `/api/v1/rag/health` | Reranker mode, vector-store namespaces, timeout |
| GET  | `/health` | Liveness + open session count |

---

## Measured performance (this dev machine, M1 / warm cache)

| Route | Total | Notes |
|---|---|---|
| DIRECT | **~0.04 ms** | Router L1 short-circuit; no embed, no vector query |
| RAG    | **~5.5 ms** | Context 0.01ms · Route 2.5ms · Embed 1.9ms · Vector 1.0ms · Rerank ~0ms (bypassed) · Format 0.02ms |

N100-profile budget was ≤ 125 ms (RAG) / ≤ 8 ms (DIRECT) — comfortable
headroom. Real N100 numbers land in `docs/varun_bench.md` once run on
target hardware.

---

## Known follow-ups (not blocking Sprint 1)

- **L2 FastText classifier** — router degrades to L1 + L3 without it. Training script and 900-example corpus outstanding (README §7 Q2).
- **Router L3 embedding reuse** — the L3 layer embeds the query, then the orchestrator embeds it again. Documented anti-pattern (README §6). Small (~2 ms) win to plumb through.
- **Real ONNX reranker** — floor-hardware auto-bypass is active, so `enabled: on` currently raises `NotImplementedError`. Ship the quantized `bge-reranker-base-int8.onnx` before turning on.
- **1,000-turn soak** — Exit Gate 9 requires it. Bench harness (`tests/bench_rag_latency.py`) covers p50/p95/p99; add the soak loop before handoff.
