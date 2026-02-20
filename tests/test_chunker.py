"""Tests for indexing/chunker.py."""

from __future__ import annotations

import pytest

from cog_rag.indexing.chunker import Chunk, chunk_document


def test_basic_chunking():
    text = "A" * 200
    chunks = chunk_document(text, "doc1", chunk_size=100, chunk_overlap=10)
    assert len(chunks) >= 2
    for c in chunks:
        assert isinstance(c, Chunk)
        assert c.doc_id == "doc1"
        assert len(c.chunk_id) == 36  # UUID


def test_single_chunk_when_text_fits():
    text = "Short text."
    chunks = chunk_document(text, "doc1", chunk_size=512, chunk_overlap=64)
    assert len(chunks) == 1
    assert chunks[0].text == text
    assert chunks[0].char_start == 0
    assert chunks[0].char_end == len(text)


def test_empty_text_returns_empty():
    assert chunk_document("", "doc1") == []
    assert chunk_document("   ", "doc1") == []


def test_overlap_gte_chunk_size_raises():
    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_document("some text", "doc1", chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_document("some text", "doc1", chunk_size=50, chunk_overlap=60)


def test_final_chunk_reaches_end():
    text = "X" * 150
    chunks = chunk_document(text, "doc1", chunk_size=100, chunk_overlap=20)
    assert chunks[-1].char_end == len(text)
    assert chunks[-1].text == text[chunks[-1].char_start :]


def test_chunk_ids_are_unique():
    text = "X" * 2000
    chunks = chunk_document(text, "doc1", chunk_size=100, chunk_overlap=10)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_char_boundaries_are_consistent():
    text = "Hello world! " * 50
    chunks = chunk_document(text, "doc1", chunk_size=80, chunk_overlap=15)
    for c in chunks:
        assert c.text == text[c.char_start : c.char_end]


def test_step_calculated_correctly():
    text = "A" * 300
    chunk_size, chunk_overlap = 100, 20
    step = chunk_size - chunk_overlap
    chunks = chunk_document(text, "d", chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    # First two chunks should start 'step' apart (unless only 1 chunk).
    if len(chunks) >= 2:
        assert chunks[1].char_start == step


def test_uses_settings_defaults():
    """chunk_document should use settings when no size/overlap passed."""
    from cog_rag.config import settings
    text = "X" * (settings.chunk_size + 10)
    chunks = chunk_document(text, "doc_default")
    # Should produce more than 1 chunk since text > chunk_size.
    assert len(chunks) >= 2
