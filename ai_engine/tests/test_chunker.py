"""Phase 4 chunker tests (README Exit Gate 4).

Uses a whitespace tokenizer as the ``Tokenizer`` fake — the chunker treats
tokenizers as an opaque length source, so this is sufficient for correctness
tests. The real ONNX tokenizer lands in Phase 3.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai_engine.services.rag.contracts import ScoredChunk
from ai_engine.services.rag.ingest.chunker import (
    REQUIRED_METADATA_KEYS,
    ChunkerError,
    PageRecord,
    chunk_page,
    chunk_pages,
    load_page_records,
)


class WhitespaceTokenizer:
    """Fake tokenizer: whitespace split → token count.

    Provides both ``encode`` and ``decode`` so ``_iter_windows`` exercises
    its production-path (decode-based) branch, not just the fallback.
    """

    def encode(self, text: str) -> list[int]:
        return list(range(len(text.split())))

    def decode(self, ids):
        # Windows are opaque; the chunker only cares about length. Return a
        # placeholder shaped like a slice so tests can count words.
        return " ".join(["w"] * len(ids))


@pytest.fixture
def tok() -> WhitespaceTokenizer:
    return WhitespaceTokenizer()


# ---------------------------------------------------------------------------
# PageRecord
# ---------------------------------------------------------------------------


def test_page_record_from_dict_ok():
    rec = PageRecord.from_dict(
        {"textbook": "T", "chapter": "C", "page": 3, "text": "hello world", "lang": "en"}
    )
    assert rec.page == 3 and rec.lang == "en"


@pytest.mark.parametrize(
    "bad",
    [
        {"chapter": "C", "page": 1, "text": "x", "lang": "en"},          # no textbook
        {"textbook": "T", "page": 1, "text": "x", "lang": "en"},         # no chapter
        {"textbook": "T", "chapter": "C", "text": "x", "lang": "en"},    # no page
    ],
)
def test_page_record_missing_keys_raise(bad):
    with pytest.raises(ChunkerError, match="missing required keys"):
        PageRecord.from_dict(bad)


def test_page_record_negative_page_raises():
    with pytest.raises(ChunkerError, match="non-negative"):
        PageRecord.from_dict(
            {"textbook": "T", "chapter": "C", "page": -1, "text": "x", "lang": "en"}
        )


# ---------------------------------------------------------------------------
# chunk_page — boundaries, windowing, metadata
# ---------------------------------------------------------------------------


def _rec(text: str, page: int = 1) -> PageRecord:
    return PageRecord(textbook="7 Science", chapter="Photosynthesis", page=page, text=text, lang="en")


def test_short_page_yields_single_chunk(tok):
    rec = _rec("only three words here")  # 4 tokens < target
    chunks = chunk_page(
        rec, grade="7", subject="science", tokenizer=tok,
        target_tokens=10, overlap_tokens=2,
    )
    assert len(chunks) == 1
    assert chunks[0].text == "only three words here"


def test_empty_page_yields_no_chunks(tok):
    rec = _rec("   \n  ")
    chunks = chunk_page(
        rec, grade="7", subject="science", tokenizer=tok,
        target_tokens=10, overlap_tokens=2,
    )
    assert chunks == []


def test_windowing_respects_target_and_overlap(tok):
    # 25 tokens, target=10, overlap=2 ⇒ step=8 ⇒ starts at 0, 8, 16 ⇒ 3 windows.
    text = " ".join(f"w{i}" for i in range(25))
    rec = _rec(text)
    chunks = chunk_page(
        rec, grade="7", subject="science", tokenizer=tok,
        target_tokens=10, overlap_tokens=2,
    )
    assert len(chunks) == 3
    # Every non-final window is exactly ``target`` tokens long.
    assert len(chunks[0].text.split()) == 10
    assert len(chunks[1].text.split()) == 10
    # The tail is <= target and > overlap (else the previous step would cover it).
    assert 0 < len(chunks[2].text.split()) <= 10


def test_never_merges_across_pages(tok):
    pages = [_rec("a b c d e", page=1), _rec("f g h i j", page=2)]
    chunks = chunk_pages(
        pages, grade="7", subject="science", tokenizer=tok,
        target_tokens=100, overlap_tokens=0,
    )
    assert len(chunks) == 2
    assert chunks[0].metadata["page"] == 1
    assert chunks[1].metadata["page"] == 2
    # Each page produced independently — no chunk spans both.
    assert chunks[0].metadata["chunk_id"] != chunks[1].metadata["chunk_id"]


def test_every_chunk_carries_all_seven_metadata_fields(tok):
    rec = _rec("one two three four five six seven eight nine ten")
    chunks = chunk_page(
        rec, grade="7", subject="science", tokenizer=tok,
        target_tokens=4, overlap_tokens=1,
    )
    assert chunks, "expected at least one chunk"
    for c in chunks:
        for key in REQUIRED_METADATA_KEYS:
            assert key in c.metadata, f"{key} missing from metadata"
        # chunk_id in metadata must equal the ScoredChunk's own id.
        assert c.metadata["chunk_id"] == c.chunk_id


# ---------------------------------------------------------------------------
# Stable IDs across rebuilds (Exit Gate 4)
# ---------------------------------------------------------------------------


def test_chunk_ids_stable_across_rebuilds(tok):
    rec = _rec("one two three four five six seven eight nine ten eleven twelve")

    def build() -> list[ScoredChunk]:
        return chunk_page(
            rec, grade="7", subject="science", tokenizer=tok,
            target_tokens=5, overlap_tokens=1,
        )

    first = build()
    second = build()
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    # And IDs are unique within a page.
    assert len({c.chunk_id for c in first}) == len(first)


def test_chunk_id_changes_if_page_changes(tok):
    rec_a = _rec("same text same text same text", page=1)
    rec_b = _rec("same text same text same text", page=2)
    a = chunk_page(rec_a, grade="7", subject="science", tokenizer=tok,
                   target_tokens=100, overlap_tokens=0)
    b = chunk_page(rec_b, grade="7", subject="science", tokenizer=tok,
                   target_tokens=100, overlap_tokens=0)
    assert a[0].chunk_id != b[0].chunk_id


# ---------------------------------------------------------------------------
# Invalid config
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target,overlap", [(0, 0), (10, 10), (10, 11), (5, -1)])
def test_invalid_windowing_config_raises(tok, target, overlap):
    rec = _rec("plenty of words here to force windowing to attempt to run")
    with pytest.raises(ChunkerError):
        chunk_page(
            rec, grade="7", subject="science", tokenizer=tok,
            target_tokens=target, overlap_tokens=overlap,
        )


# ---------------------------------------------------------------------------
# load_page_records
# ---------------------------------------------------------------------------


def test_load_page_records_round_trip(tmp_path: Path):
    p = tmp_path / "chap.jsonl"
    payload = [
        {"textbook": "T", "chapter": "C", "page": 1, "text": "hello", "lang": "en"},
        {"textbook": "T", "chapter": "C", "page": 2, "text": "world", "lang": "te"},
    ]
    p.write_text("\n".join(json.dumps(r) for r in payload) + "\n", encoding="utf-8")
    recs = load_page_records(p)
    assert [r.page for r in recs] == [1, 2]
    assert recs[1].lang == "te"


def test_load_page_records_bad_json_raises(tmp_path: Path):
    p = tmp_path / "bad.jsonl"
    p.write_text("not json at all", encoding="utf-8")
    with pytest.raises(ChunkerError, match="invalid JSON"):
        load_page_records(p)


def test_load_page_records_missing_file_raises(tmp_path: Path):
    with pytest.raises(ChunkerError, match="cannot read"):
        load_page_records(tmp_path / "nope.jsonl")
