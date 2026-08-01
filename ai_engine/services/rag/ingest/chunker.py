"""Page-aware chunker (README Phase 4, EDDS §1.3 dev-only ingestion).

Chunks stay **within page boundaries** — a citation must point to exactly one
page (EDDS §13.4). Token counts are measured with the *embedder's* tokenizer
(injected as a ``Tokenizer`` Protocol) because Telugu tokenizes ~2-3x denser
than English; whitespace splitting would blow ``max_seq_len``.

Chunk IDs are ``sha1(textbook|chapter|page|idx)[:16]`` so a rebuild produces
byte-identical IDs and Chroma upserts stay idempotent (Exit Gate 4).

This module is intentionally sync — build-time only, never imported by the
FastAPI request path.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Protocol, runtime_checkable

from ai_engine.services.rag.contracts import ScoredChunk

log = logging.getLogger(__name__)

# The seven metadata fields Exit Gate 4 requires on every chunk. Kept as a
# constant so tests can assert completeness without duplicating the list.
REQUIRED_METADATA_KEYS: tuple[str, ...] = (
    "textbook",
    "chapter",
    "page",
    "grade",
    "subject",
    "lang",
    "chunk_id",
)


class ChunkerError(ValueError):
    """Raised for malformed input records or invalid chunker configuration."""


@runtime_checkable
class Tokenizer(Protocol):
    """Minimal tokenizer surface the chunker needs.

    Phase 3's ONNX embedder will supply a Rust ``tokenizers`` wrapper that
    satisfies this. Tests use a whitespace fake — behavior is identical as
    long as ``encode`` returns a list whose length is the token count.
    """

    def encode(self, text: str) -> list[int]: ...


@dataclass(frozen=True)
class PageRecord:
    """One row of the corpus JSONL (README Phase 4.1)."""

    textbook: str
    chapter: str
    page: int
    text: str
    lang: str

    @classmethod
    def from_dict(cls, d: dict) -> "PageRecord":
        missing = [k for k in ("textbook", "chapter", "page", "text", "lang") if k not in d]
        if missing:
            raise ChunkerError(f"page record missing required keys: {missing}")
        if not isinstance(d["page"], int) or d["page"] < 0:
            raise ChunkerError(f"page must be a non-negative int, got {d['page']!r}")
        return cls(
            textbook=str(d["textbook"]),
            chapter=str(d["chapter"]),
            page=d["page"],
            text=str(d["text"]),
            lang=str(d["lang"]),
        )


def _chunk_id(textbook: str, chapter: str, page: int, idx: int, lang: str = "") -> str:
    # ``lang`` is part of the key so multilingual editions of the same page
    # (English + Telugu of "7 Science / Photosynthesis / p.43") get distinct
    # IDs and can coexist in the same namespace.
    key = f"{textbook}|{chapter}|{page}|{idx}|{lang}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def _iter_windows(
    tokenizer: Tokenizer,
    text: str,
    target: int,
    overlap: int,
) -> Iterator[str]:
    """Yield ``text`` sliced into overlapping windows of ~``target`` tokens.

    A page shorter than ``target`` yields exactly one window (the whole page).
    Overlap is measured in tokens, not chars, so Telugu overlap byte-length
    tracks English despite the density difference.
    """
    if target <= 0:
        raise ChunkerError(f"target_tokens must be > 0, got {target}")
    if overlap < 0 or overlap >= target:
        raise ChunkerError(
            f"overlap_tokens must satisfy 0 <= overlap < target; got overlap={overlap}, target={target}"
        )

    tokens = tokenizer.encode(text)
    n = len(tokens)
    if n == 0:
        return
    if n <= target:
        yield text
        return

    step = target - overlap
    decode = getattr(tokenizer, "decode", None)
    words = text.split() if not callable(decode) else None

    start = 0
    while start < n:
        end = min(start + target, n)
        window_ids = tokens[start:end]
        if callable(decode):
            yield decode(window_ids)
        else:
            # Whitespace-tokenizer branch: reconstruct from the same split.
            assert words is not None
            yield " ".join(words[start:end])
        if end == n:
            break
        start += step


def chunk_page(
    record: PageRecord,
    *,
    grade: str,
    subject: str,
    tokenizer: Tokenizer,
    target_tokens: int,
    overlap_tokens: int,
) -> list[ScoredChunk]:
    """Chunk a single page into ``ScoredChunk`` records.

    Never merges across pages (README Phase 4.2). Empty / whitespace-only
    pages yield ``[]`` — they'd only pollute the index.
    """
    text = record.text.strip()
    if not text:
        return []

    chunks: list[ScoredChunk] = []
    for idx, window in enumerate(
        _iter_windows(tokenizer, text, target_tokens, overlap_tokens)
    ):
        cid = _chunk_id(record.textbook, record.chapter, record.page, idx, record.lang)
        metadata = {
            "textbook": record.textbook,
            "chapter": record.chapter,
            "page": record.page,
            "grade": grade,
            "subject": subject,
            "lang": record.lang,
            "chunk_id": cid,
        }
        chunks.append(
            ScoredChunk(
                chunk_id=cid,
                text=window,
                score=0.0,
                metadata=metadata,
                embedding=None,
            )
        )
    return chunks


def chunk_pages(
    records: Iterable[PageRecord],
    *,
    grade: str,
    subject: str,
    tokenizer: Tokenizer,
    target_tokens: int,
    overlap_tokens: int,
) -> list[ScoredChunk]:
    """Chunk a whole corpus (one chapter's JSONL) in page order."""
    out: list[ScoredChunk] = []
    for rec in records:
        out.extend(
            chunk_page(
                rec,
                grade=grade,
                subject=subject,
                tokenizer=tokenizer,
                target_tokens=target_tokens,
                overlap_tokens=overlap_tokens,
            )
        )
    return out


def load_page_records(jsonl_path: str | Path) -> list[PageRecord]:
    """Read a corpus JSONL file into ``PageRecord`` list.

    Malformed lines fail loudly with ``ChunkerError`` — silent skips would let
    a corrupt corpus ship with missing pages that citations later can't
    reproduce.
    """
    path = Path(jsonl_path)
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as e:
        raise ChunkerError(f"cannot read corpus file {path}: {e}") from e

    records: list[PageRecord] = []
    for lineno, line in enumerate(raw.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as e:
            raise ChunkerError(f"{path}:{lineno}: invalid JSON: {e}") from e
        try:
            records.append(PageRecord.from_dict(data))
        except ChunkerError as e:
            raise ChunkerError(f"{path}:{lineno}: {e}") from e
    return records


__all__ = [
    "ChunkerError",
    "PageRecord",
    "REQUIRED_METADATA_KEYS",
    "Tokenizer",
    "chunk_page",
    "chunk_pages",
    "load_page_records",
]
