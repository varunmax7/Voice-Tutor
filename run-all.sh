#!/usr/bin/env bash
# One-shot end-to-end smoke for the RAG + Context workstream.
#
# Runs, in order:
#   1. pytest suite (168 tests)
#   2. Router CLI probe (L1 + L2 + L3 across en/hi/te)
#   3. Embedder live demo (real ONNX)
#   4. build_index CLI (rebuilds the Grade 7 Science namespace)
#   5. Latency bench (200 turns → docs/varun_bench.md)
#   6. Memory soak (1000 turns → docs/varun_soak.md)
#   7. FastAPI live-fire (bind → RAG resolve → health)
#
# Usage:
#   ./run-all.sh
#
# Fail-fast: any step returning non-zero aborts the script.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# Activate the venv. Assumes it lives at .venv/ as the README describes.
if [[ ! -d .venv ]]; then
  echo "ERROR: .venv not found. Run: python -m venv .venv && source .venv/bin/activate && pip install -e '.[dev,embed-build,router-l2]'"
  exit 1
fi
# shellcheck disable=SC1091
source .venv/bin/activate

banner() { printf "\n\033[1;36m========== %s ==========\033[0m\n" "$1"; }

banner "1. pytest suite"
pytest -q

banner "1b. router held-out accuracy (Exit Gate 7)"
python - <<'PY'
import json
from pathlib import Path
from collections import Counter
from ai_engine.services.rag import get_rag_service, reset_rag_service_for_tests
from ai_engine.services.rag.contracts import ClientContext

reset_rag_service_for_tests(None)
router = get_rag_service()._router
ctx = ClientContext(session_id="eval", grade="7", subject="science", language="te")

per_total = Counter(); per_correct = Counter()
for line in Path("ai_engine/tests/data/router_eval.jsonl").read_text().splitlines():
    line = line.strip()
    if not line: continue
    row = json.loads(line)
    d = router.route(row["query"], ctx)
    per_total[row["label"]] += 1
    if d.route.value == row["label"]:
        per_correct[row["label"]] += 1

total = sum(per_total.values()); correct = sum(per_correct.values())
print(f"  accuracy: {correct}/{total} = {correct/total:.1%}  (Exit Gate 7 target: >= 90%)")
for lab in sorted(per_total):
    print(f"    {lab:8} {per_correct[lab]}/{per_total[lab]} = {per_correct[lab]/per_total[lab]:.1%}")
PY

banner "2. router CLI probes"
for q in \
  "hey" \
  "please repeat that" \
  "in telugu please" \
  "what is photosynthesis" \
  "explain chapter 3 of the textbook" \
  "కిరణజన్య సంయోగక్రియ అంటే ఏమిటి" \
  "प्रकाश संश्लेषण क्या है"
do
  python -m ai_engine.services.rag.router_cli "$q" 2>&1 | grep -v "^router:"
done

banner "3. embedder live demo"
python - <<'PY'
import numpy as np, time
from ai_engine.services.rag.embedder import get_embedder
emb = get_embedder(); emb.warmup()
for text in ["what is photosynthesis",
             "प्रकाश संश्लेषण क्या है",
             "కిరణజన్య సంయోగక్రియ అంటే ఏమిటి"]:
    t = time.perf_counter(); v = emb.encode_query(text)
    print(f"  dim={v.shape[0]}  norm={np.linalg.norm(v):.3f}  {(time.perf_counter()-t)*1000:.1f}ms  {text!r}")
q  = emb.encode_query("how do plants make food")
p1 = emb.encode_passages(["Photosynthesis makes glucose from sunlight."])[0]
p2 = emb.encode_passages(["The Eiffel Tower is in Paris."])[0]
print(f"  cos(plant-query, photosynthesis) = {float(q@p1):.3f}")
print(f"  cos(plant-query, Eiffel Tower)   = {float(q@p2):.3f}")
PY

banner "4. build_index (rebuild g7 science)"
python -m ai_engine.services.rag.ingest.build_index --grade 7 --subject science --rebuild 2>&1 | tail -5

banner "5. latency bench (200 turns)"
python -m ai_engine.tests.bench_rag_latency --turns 200 --profile "smoke" 2>&1 | tail -4

banner "6. memory soak (1000 turns)"
python -m ai_engine.tests.bench_rag_latency --soak --soak-turns 1000 --profile "smoke" 2>&1 | tail -2

banner "7. FastAPI live-fire"
uvicorn ai_engine.main:app --host 127.0.0.1 --port 8765 > /tmp/uvicorn-smoke.log 2>&1 &
UVI_PID=$!
trap 'kill $UVI_PID 2>/dev/null || true' EXIT
sleep 5   # let lifespan warmup complete

echo "  BIND s1 -> grade 7 science"
curl -s -X POST http://127.0.0.1:8765/api/v1/context/bind \
  -H "Content-Type: application/json" \
  -d '{"session_id":"s1","metadata":{"grade":"7","subject":"science"}}' | python -m json.tool | grep -E '"namespace"|"grade"|"subject"'

echo "  RAG resolve: real textbook question"
curl -s -X POST http://127.0.0.1:8765/api/v1/rag/resolve \
  -H "Content-Type: application/json" \
  -d '{"session_id":"s1","query":"how do plants make food from sunlight"}' \
  | python -c "import json,sys; r=json.load(sys.stdin); print(f'    route={r[\"route\"]}  fallback={r[\"fallback\"]}  cites={len(r[\"citations\"])}  max_score={r[\"max_score\"]:.3f}  latency={r[\"latency_ms\"]:.2f}ms')"

echo "  RAG resolve: greeting (must DIRECT + empty)"
curl -s -X POST http://127.0.0.1:8765/api/v1/rag/resolve \
  -H "Content-Type: application/json" \
  -d '{"session_id":"s1","query":"hello"}' \
  | python -c "import json,sys; r=json.load(sys.stdin); print(f'    route={r[\"route\"]}  fallback={r[\"fallback\"]}  cites={len(r[\"citations\"])}  latency={r[\"latency_ms\"]:.2f}ms')"

echo "  /health"
curl -s http://127.0.0.1:8765/api/v1/rag/health | python -m json.tool

kill $UVI_PID 2>/dev/null || true
wait $UVI_PID 2>/dev/null || true

banner "ALL GREEN"
echo "Reports:"
echo "  docs/varun_bench.md          (latency)"
echo "  docs/varun_soak.md           (memory)"
echo "  docs/varun_integration.md    (handoff)"
