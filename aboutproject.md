# SRISHTI SHIKSHA - RAG and Context Engine Workstream

**Owner:** Varun
**Scope:** RAG Engine, RAG Router, Context Engine, vector stores, reranker, and context REST routes.
**Parent spec:** SRISHTI SHIKSHA - Conversational Voice Tutor (EDDS v1.0).

---

## 1. What this project is

SRISHTI SHIKSHA is an offline-first conversational voice tutor for Indian school students. A student speaks a question, the system decides whether it needs textbook grounding or is just conversational, and if grounding is required it retrieves relevant textbook passages and hands them to a downstream Large Language Model as prompt context.

This workstream owns the retrieval half of that pipeline. It does not run the LLM, does not do speech recognition, does not build the UI, and does not manage the WebSocket. It exposes one Python coroutine and three REST routes; everything else calls into those.

The entire pipeline runs offline on floor hardware (Intel N100, 8 GB RAM, no GPU, AVX2) with no network access at inference time.

## 2. Scope of Varun's part

The workstream owns the following files under `ai_engine/`:

```
ai_engine/
  core/
    context_engine.py             Session view-state cache (in-RAM, TTL-evicted)
  api/routes/
    context.py                    POST /bind, GET, DELETE for the context cache
    rag.py                        POST /resolve, GET /health for the RAG pipeline
  services/rag/
    __init__.py                   Singleton assembly: get_rag_service()
    contracts.py                  FROZEN Pydantic + Protocol contract surface
    vector_client.py              IVectorStore + Chroma implementation
    embedder.py                   ONNX int8 multilingual-e5-small wrapper
    reranker.py                   Cross-encoder reranker with hardware bypass
    router.py                     3-layer RAG router (L1 heuristics + L2 + L3)
    router_l2.py                  FastText classifier wrapper (numpy-2 shim)
    router_cli.py                 Dev CLI: classify one query interactively
    centroids.py                  Per-namespace centroid store (router L3 data)
    rag_engine.py                 Orchestrator implementing RAGService
    ingest/
      chunker.py                  Page-aware tokenizer-driven chunker
      build_index.py              Dev CLI: ingest corpus -> Chroma + centroids
      download_embedder.py        Build-time HF fetch + int8 quantize
  config/
    rag.yaml                      Every tunable (no hardcoded numbers elsewhere)
    loader.py                     Strict Pydantic loader; fails loud on bad YAML
  data/
    corpus/7/science/
      photosynthesis.jsonl        Seed corpus, English, 20 pages
      photosynthesis_te.jsonl     Seed corpus, Telugu, 20 pages
    router/
      router_train.txt            FastText training corpus (928 examples)
      router.ftz                  Quantized L2 classifier (190 KB, gitignored)
      centroids.npz               Per-namespace centroid vectors
      train_router.py             Dev CLI: retrain router.ftz
    chroma/                       Persistent Chroma HNSW store (gitignored)
    models/                       ONNX weights (gitignored)
  tests/
    test_config.py, test_context_engine.py, test_contracts.py,
    test_routes_context.py, test_vector_client.py, test_chunker.py,
    test_embedder.py, test_reranker.py, test_router.py,
    test_centroids.py, test_rag_engine.py, test_router_eval.py
    bench_rag_latency.py          Latency bench + memory soak harness
    data/router_eval.jsonl        Held-out 165-query eval set
```

Additional top-level artefacts:

```
docs/varun_integration.md         Handoff guide for Rishanth and Manya
docs/varun_bench.md               p50/p95/p99 latency per stage per route
docs/varun_soak.md                RSS trace across 1000 turns
run-all.sh                        One-command end-to-end smoke
aboutproject.md                   This file
```

## 3. Architecture

Request flow when Rishanth calls `resolve(session_id, query)`:

```
                                 +----------------------+
   session_id, query  ---------->|  DefaultRagEngine    |
                                 |  .resolve()          |
                                 +----------+-----------+
                                            |
        1. context lookup                   v
                                    +---------------+
                                    | ContextEngine |
                                    | (asyncio dict)|
                                    +-------+-------+
                                            |
        2. route decision                   v
                                    +---------------+
                                    |   RagRouter   |
                                    |               |
                                    |  L1 regex     |  <-- greetings, meta, textbook markers
                                    |  L2 FastText  |  <-- .ftz classifier
                                    |  L3 centroid  |  <-- cosine vs namespace centroid
                                    +-------+-------+
                              route!=RAG    |    route==RAG
                    fallback empty <--------+-------------------->
                                                              |
        3. embed query                                        v
                                                    +------------------+
                                                    |   ONNXEmbedder   |
                                                    | e5-small int8    |
                                                    +--------+---------+
                                                             |
        4. vector query                                      v
                                                    +------------------+
                                                    | ChromaVectorStore|
                                                    | HNSW cosine      |
                                                    +--------+---------+
                                                             |
        5. threshold check           max_score < 0.50 -> fallback
                                     max_score >= 0.50        |
                                                              v
        6. rerank                                   +------------------+
                                                    |   RagReranker    |
                                                    | (bypassed on     |
                                                    |  N100 hardware)  |
                                                    +--------+---------+
                                                             |
        7. format + cite                                     v
                                                    +------------------+
                                                    | context_text +   |
                                                    | Citation list    |
                                                    +--------+---------+
                                                             |
                                                             v
                                        RetrievalResult(context_text, citations,
                                                        max_score, fallback,
                                                        route, latency_ms,
                                                        stage_timings)
```

Every stage populates its slot in `stage_timings`. The whole body runs inside a `try/except` + `asyncio.wait_for(timeout=settings.timeout_ms/1000)` so `resolve()` never raises. On any failure the caller gets a `RetrievalResult(fallback=True)` with a logged warning and the voice loop keeps going.

## 4. Public contract

Two entry points. Everything else is internal.

### 4.1 Python singleton (for Rishanth's Conversation Manager)

```python
from ai_engine.services.rag import get_rag_service

service = get_rag_service()                           # constructs on first call
result  = await service.resolve(session_id, query)    # never raises

if result.fallback:
    context_text = ""                                 # default tutor prompt path
else:
    context_text = result.context_text                # already section-2.4 formatted
    citations    = result.citations                   # flow to Manya's WS layer
```

`ClientContext.to_prompt_vars()` returns every template variable the Prompt Manager expects, all as non-None strings.

### 4.2 REST surface (debug + Manya's WS layer)

| Verb | Path                              | Purpose                                         |
|------|-----------------------------------|-------------------------------------------------|
| POST | `/api/v1/context/bind`            | Bind grade/subject/chapter to a session         |
| GET  | `/api/v1/context/{session_id}`    | Read current session context                    |
| DEL  | `/api/v1/context/{session_id}`    | Explicit unbind                                 |
| POST | `/api/v1/rag/resolve`             | End-to-end pipeline for a `(session_id, query)` |
| GET  | `/api/v1/rag/health`              | Reranker mode, vector-store namespaces, timeout |
| GET  | `/health`                         | Liveness plus open session count                |

Interactive Swagger docs at `http://127.0.0.1:8000/docs` once the server is running.

### 4.3 The `Citation` dict (do not rename these keys)

```json
{
  "textbook":  "7th Class Science",
  "chapter":   "Photosynthesis",
  "page":      43,
  "chunk_id":  "7f5037b052b8f331",
  "score":     0.89
}
```

Manya's client parses `textbook`, `chapter`, `page` positionally per EDDS section 14.2.

## 5. How to install

Requires Python 3.11 or 3.12.

```bash
# 1. Clone and enter the project
cd "Voice Tutor"

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate                             # Windows: .venv\Scripts\activate

# 3. Install runtime + dev + build-time optional deps
pip install -e ".[dev,embed-build,router-l2]"
```

Dependency groups:
- Core runtime: `fastapi`, `uvicorn`, `pydantic`, `chromadb`, `onnxruntime`, `tokenizers`, `numpy`.
- `dev`: `pytest`, `pytest-asyncio`, `pytest-cov`, `ruff`.
- `embed-build`: `huggingface_hub`, `onnx` (only for the one-time download/quantize step).
- `router-l2`: `fasttext-wheel` (only for training and loading `router.ftz`).

## 6. How to prepare data

Two one-time build steps produce the artefacts the runtime consumes.

### 6.1 Download and int8-quantize the embedder

```bash
python -m ai_engine.services.rag.ingest.download_embedder
```

Fetches `intfloat/multilingual-e5-small` (fp32 ONNX + fast tokenizer) from Hugging Face, runs `onnxruntime.quantization.quantize_dynamic`, and writes:

- `ai_engine/models/multilingual-e5-small-int8.onnx` (about 118 MB)
- `ai_engine/models/multilingual-e5-small/tokenizer.json` and friends

Skips work if outputs already exist; pass `--force` to rebuild.

### 6.2 Build the Chroma index for a subject

```bash
python -m ai_engine.services.rag.ingest.build_index --grade 7 --subject science --rebuild
```

For each JSONL file under `ai_engine/data/corpus/{grade}/{subject}/`, this:

1. Loads page records (one JSON object per line: `textbook, chapter, page, text, lang`).
2. Chunks each page using the embedder's own tokenizer at 400 tokens with 80 overlap, never crossing page boundaries.
3. Assigns a stable `chunk_id = sha1(textbook|chapter|page|idx|lang)[:16]`.
4. Embeds all chunks in batches of 16.
5. Upserts into the Chroma collection named `tg_g{grade}_{subject}` (e.g. `tg_g7_science`).
6. Recomputes the per-namespace centroid vector and updates `ai_engine/data/router/centroids.npz`.

Prints chunk count, collection name, and wall time.

### 6.3 Train the router L2 classifier

```bash
python ai_engine/data/router/train_router.py
```

Reads `ai_engine/data/router/router_train.txt` (928 labelled examples across `textbook`, `general`, `meta` in English, Hindi, Telugu, and Latin transliteration), trains a supervised FastText model with bounded feature buckets (`dim=16`, `bucket=20000`) so the quantized `router.ftz` stays under 200 KB. Also prints per-probe sanity predictions.

## 7. How to run the API

```bash
uvicorn ai_engine.main:app --reload
```

On startup the FastAPI lifespan hook:
1. Validates `rag.yaml` (fails loud on any bad key).
2. Starts the Context Engine background purge task.
3. Warms the embedder (one dummy encode) and the vector store (one dummy query per namespace) so first-turn latency is not a cold-start.

Open `http://127.0.0.1:8000/docs` to poke the endpoints from Swagger, or curl:

```bash
# Bind a session
curl -s -X POST http://127.0.0.1:8000/api/v1/context/bind \
     -H "Content-Type: application/json" \
     -d '{"session_id":"s1","metadata":{"grade":"7","subject":"science"}}'

# End-to-end RAG resolve
curl -s -X POST http://127.0.0.1:8000/api/v1/rag/resolve \
     -H "Content-Type: application/json" \
     -d '{"session_id":"s1","query":"how do plants make food from sunlight"}'
```

## 8. How to test

### 8.1 One command that runs everything

```bash
./run-all.sh
```

Runs, in order:
1. pytest suite (all unit and integration tests).
2. Router held-out accuracy check against `tests/data/router_eval.jsonl`.
3. Router CLI probes across English/Hindi/Telugu.
4. Live embedder demo with recall sanity check.
5. `build_index --rebuild` on Grade 7 Science.
6. 200-turn latency bench that writes `docs/varun_bench.md`.
7. 1000-turn memory soak that writes `docs/varun_soak.md`.
8. FastAPI live-fire: bind, RAG resolve on a textbook question, DIRECT on a greeting, health check.

Every step exits non-zero on failure; the script uses `set -euo pipefail`.

### 8.2 Individual test slices

```bash
# Just the pytest suite
pytest -q

# Just the router accuracy check
pytest ai_engine/tests/test_router_eval.py -v

# Just one module's coverage
pytest ai_engine/tests/test_rag_engine.py --cov=ai_engine.services.rag.rag_engine

# Latency bench only
python -m ai_engine.tests.bench_rag_latency --turns 200 --profile "dev"

# Memory soak only
python -m ai_engine.tests.bench_rag_latency --soak --soak-turns 1000
```

### 8.3 Interactive router probe

```bash
# One-shot
python -m ai_engine.services.rag.router_cli "explain chapter 3 of the textbook"

# REPL (blank line or 'quit' to exit)
python -m ai_engine.services.rag.router_cli
```

## 9. Configuration

All tunables live in `ai_engine/config/rag.yaml`. Any literal number in a `.py` file outside `config/loader.py` is a defect.

| Key                                | Default | What it controls                                                        |
|------------------------------------|---------|-------------------------------------------------------------------------|
| `retrieval.top_k`                  | 12      | Chunks the vector store returns before reranking                        |
| `retrieval.top_n`                  | 4       | Chunks that survive reranking and appear in the prompt                  |
| `retrieval.similarity_threshold`   | 0.50    | Below max score, fallback (EDDS 13.3)                                   |
| `retrieval.max_context_chars`      | 1800    | Hard cap on emitted `context_text`                                      |
| `chunking.target_tokens`           | 400     | Chunk size in embedder tokens                                           |
| `chunking.overlap_tokens`          | 80      | Window overlap                                                          |
| `router.min_query_chars`           | 3       | Below this, CLARIFY                                                     |
| `router.fasttext_confidence_min`   | 0.65    | L2 threshold                                                            |
| `router.centroid_similarity_min`   | 0.45    | L3 threshold                                                            |
| `rerank.enabled`                   | auto    | `auto` bypasses on N100-class CPUs, `on` forces active, `off` bypasses  |
| `context.session_ttl_seconds`      | 1800    | Idle session eviction age                                               |
| `timeout_ms`                       | 300     | Whole-call timeout for `resolve()`                                      |

## 10. Verified results on M1 dev machine

From the most recent `./run-all.sh` run:

| Metric                          | Result       | README budget / target      |
|---------------------------------|--------------|-----------------------------|
| pytest total                    | 170 passed   | -                           |
| Code coverage on owned modules  | 94.24%       | >= 85%                      |
| Router held-out accuracy        | 97.6%        | >= 90% (Exit Gate 7)        |
| Embedder p95 encode             | ~1.8 ms      | < 60 ms on N100             |
| Vector query p95                | ~0.7 ms      | < 40 ms on N100             |
| RAG total p95 latency           | 2.67 ms      | <= 125 ms on N100           |
| DIRECT total p95 latency        | 0.02 ms      | <= 8 ms on N100             |
| Memory growth over 1000 turns   | +0.8 MB      | flat (<= 20 MB)             |
| Seed corpus                     | 40 pages     | ~40 pages (EN + TE)         |
| FastText training examples      | 928          | >= 900                      |
| Held-out eval queries           | 165          | ~150                        |

## 11. Design decisions worth calling out

- **Contracts frozen.** `services/rag/contracts.py` has zero imports from other project modules. Every consumer talks to Pydantic models and `Protocol` interfaces, not concrete classes. This is what lets the RAG workstream, the Conversation Manager, and the WebSocket layer be built in isolation.
- **Every layer is pluggable via null-object defaults.** Router L2 (FastText) and L3 (centroid) accept `None` and fall through cleanly. The reranker's hardware detector is a Protocol; without it the reranker defaults to bypass. That is why the workstream ships tests green even when the model files are missing.
- **`resolve()` cannot raise.** Every failure path returns `RetrievalResult(fallback=True)` and logs. A retrieval miss must degrade the answer, never break the voice loop.
- **One vector, reused (partial).** The current orchestrator embeds the query in the RAG path even when L3 already embedded it in the router. This is a documented follow-up worth ~2 ms.
- **Dev-only CLIs are excluded from coverage.** `build_index.py`, `download_embedder.py`, `router_cli.py`, `train_router.py`, and the singleton wiring are one-shot tooling, not request-path code, so the coverage gate does not apply to them.

## 12. What is not done (and why)

Three items in the README are not code-authorable from a dev laptop:

1. **Latency measured on real N100 hardware.** The M1 measurements are recorded in `docs/varun_bench.md`. Running the same `./run-all.sh` on an N100 will produce N100 numbers.
2. **Exit Gate 0 sign-off.** The frozen contracts must be acknowledged by Rishanth (Conversation Manager) and Manya (WebSocket layer) before formal freeze.
3. **Commit and push.** Per README section 0.8, work commits locally to a `varun` branch and does not push until the lead approves.

Everything else in the README is done and verifiable via `./run-all.sh`.

## 13. Handoff pointers

- **For Rishanth (Conversation Manager, Prompt Manager):** read `docs/varun_integration.md` sections "Python singleton" and "ClientContext contract for the Prompt Manager". You only need one import and one `await`.
- **For Manya (WebSocket layer):** read `docs/varun_integration.md` section "Citation dict shape". Field names are load-bearing.
- **For anyone tuning knobs:** every value is in `ai_engine/config/rag.yaml`. Change there, restart, done.
- **For anyone extending the corpus:** drop new JSONL under `ai_engine/data/corpus/{grade}/{subject}/`, rerun `build_index --rebuild`, and (if new subjects) retrain `router.ftz` after adding matching examples to `router_train.txt`.
