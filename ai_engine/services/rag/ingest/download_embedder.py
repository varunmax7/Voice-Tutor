"""Build-time downloader + int8 quantizer for the multilingual-e5-small embedder.

Never imported at runtime — keeps ``huggingface_hub`` off the FastAPI process
(README §0.6 offline-first). Run once, per machine, at install time::

    pip install -e ".[embed-build]"
    python -m ai_engine.services.rag.ingest.download_embedder

Fetches ``intfloat/multilingual-e5-small``'s pre-exported ONNX model + fast
tokenizer files from Hugging Face, then dynamic-quantizes the model to int8
via ``onnxruntime.quantization`` (no PyTorch dependency). Output paths match
``ai_engine/config/rag.yaml`` — the embedder loads them by config, not by
this script.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

from ai_engine.config.loader import load_settings

log = logging.getLogger("download_embedder")

MODEL_REPO = "intfloat/multilingual-e5-small"

# The E5 repo ships a pre-exported fp32 ONNX at ``onnx/model.onnx``.
_ONNX_REMOTE_PATH = "onnx/model.onnx"

# Fast tokenizer surface — everything the ``tokenizers.Tokenizer.from_file``
# path needs at runtime. ``sentencepiece.bpe.model`` is included because the
# XLM-R tokenizer references it even though the fast tokenizer.json is
# self-contained; ship both so we're resilient to loader-version drift.
_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
    "config.json",
)


def _resolve_paths() -> tuple[Path, Path]:
    settings = load_settings()
    model_path = Path(settings.embedder.model_path).resolve()
    tokenizer_dir = Path(settings.embedder.tokenizer_path).resolve()
    return model_path, tokenizer_dir


def _fetch(repo: str, filename: str, cache_dir: Path) -> Path:
    """Download one file from HF Hub. Wrapped so we can swap loaders later."""
    from huggingface_hub import hf_hub_download  # local import — build-time dep

    return Path(
        hf_hub_download(
            repo_id=repo,
            filename=filename,
            cache_dir=str(cache_dir),
        )
    )


def _quantize_int8(src: Path, dst: Path) -> None:
    """Dynamic-quantize ``src`` fp32 ONNX → ``dst`` int8 ONNX.

    Dynamic quantization is chosen over static because it needs no calibration
    dataset and is a lossless-enough downgrade for feature-extraction models
    of this size (~30 MB int8 vs ~120 MB fp32).
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic

    dst.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(src),
        model_output=str(dst),
        weight_type=QuantType.QInt8,
    )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(prog="download_embedder", description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-quantize even if outputs already exist.",
    )
    parser.add_argument(
        "--cache-dir",
        default=".hf_cache",
        help="Where to cache the raw HF download between runs (default: ./.hf_cache).",
    )
    args = parser.parse_args(argv)

    model_out, tokenizer_dir = _resolve_paths()

    if model_out.exists() and tokenizer_dir.exists() and not args.force:
        log.info("outputs already present, skipping (use --force to rebuild):")
        log.info("  model     = %s", model_out)
        log.info("  tokenizer = %s", tokenizer_dir)
        return 0

    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        print(
            "ERROR: huggingface_hub is not installed. Run:\n"
            '    pip install -e ".[embed-build]"',
            file=sys.stderr,
        )
        return 2

    cache = Path(args.cache_dir).resolve()
    cache.mkdir(parents=True, exist_ok=True)

    log.info("fetching model + tokenizer from %s (cache=%s)", MODEL_REPO, cache)

    fp32_src = _fetch(MODEL_REPO, _ONNX_REMOTE_PATH, cache)
    log.info("fp32 ONNX at %s (%.1f MB)", fp32_src, fp32_src.stat().st_size / 1e6)

    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    for fname in _TOKENIZER_FILES:
        try:
            src = _fetch(MODEL_REPO, fname, cache)
        except Exception as e:  # some files are optional across repo revisions
            log.warning("skipped %s: %s", fname, e)
            continue
        dst = tokenizer_dir / fname
        shutil.copyfile(src, dst)
        log.info("tokenizer file: %s (%d bytes)", dst.name, dst.stat().st_size)

    tj = tokenizer_dir / "tokenizer.json"
    if not tj.exists():
        print(
            f"ERROR: tokenizer.json missing at {tj}. The E5 repo revision "
            "may have moved — check the model card.",
            file=sys.stderr,
        )
        return 3

    log.info("quantizing → %s", model_out)
    _quantize_int8(fp32_src, model_out)
    log.info("int8 ONNX at %s (%.1f MB)", model_out, model_out.stat().st_size / 1e6)

    log.info("done. Runtime deps do not include huggingface_hub — safe to ship.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
