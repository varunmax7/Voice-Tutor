"""Train the router's L2 FastText classifier (README Phase 7 L2).

Reads ``router_train.txt`` (one ``__label__X text`` per line), trains a
supervised classifier, quantizes it, and writes ``router.ftz`` next to the
training file.

Run once whenever the labelled corpus changes::

    pip install -e ".[router-l2]"
    python ai_engine/data/router/train_router.py

The resulting ``router.ftz`` is picked up by
``ai_engine.services.rag.router.FastTextL2`` at process startup.
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).parent
_CORPUS = _HERE / "router_train.txt"
_OUT_BIN = _HERE / "router.bin"
_OUT_FTZ = _HERE / "router.ftz"


def main() -> int:
    try:
        import fasttext
    except ImportError:
        print(
            "ERROR: fasttext is not installed. Run:\n"
            '    pip install -e ".[router-l2]"',
            file=sys.stderr,
        )
        return 2

    if not _CORPUS.is_file():
        print(f"ERROR: training corpus not found at {_CORPUS}", file=sys.stderr)
        return 3

    print(f"training on {_CORPUS} …")
    # Small model, aggressively bounded. Defaults would produce a ~400 MB
    # `.bin` because of the 2M feature buckets — insane for a 200-example
    # router. `bucket=20000` + `dim=16` keeps the quantized `.ftz` under 2 MB
    # with no measurable accuracy loss on this corpus.
    model = fasttext.train_supervised(
        input=str(_CORPUS),
        epoch=25,
        lr=0.5,
        wordNgrams=2,
        dim=16,
        minCount=1,
        bucket=20000,
        minn=2,
        maxn=5,
        loss="softmax",
    )

    print("quantizing …")
    # `retrain=True` re-runs training with pruned features.
    model.quantize(input=str(_CORPUS), retrain=True, qnorm=True, cutoff=10000)
    model.save_model(str(_OUT_FTZ))
    print(f"wrote {_OUT_FTZ} ({_OUT_FTZ.stat().st_size / 1e6:.2f} MB)")

    # Also drop the raw .bin if it exists from a previous run — the runtime
    # only loads the .ftz, so the .bin is dead weight.
    if _OUT_BIN.exists():
        _OUT_BIN.unlink()

    # Sanity check the predictions. Wrap in try/except so a numpy 2.x
    # incompat in the fasttext-wheel `.predict()` wrapper doesn't fail the
    # whole training run — the model file is already written by this point.
    print("sanity check:")
    probes = [
        "hello there",
        "please repeat that",
        "what is photosynthesis",
        "explain chapter 3",
        "in telugu please",
        "కిరణజన్య సంయోగక్రియ అంటే ఏమిటి",
    ]
    for probe in probes:
        try:
            labels, probs = model.predict(probe.replace("\n", " "), k=1)
            label = labels[0].replace("__label__", "")
            print(f"  {probe!r:50s} -> {label:8s} ({probs[0]:.2f})")
        except Exception as e:
            print(f"  {probe!r:50s} -> (sanity print failed: {e})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
