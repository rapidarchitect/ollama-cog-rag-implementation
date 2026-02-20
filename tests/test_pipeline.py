"""Tests for pipeline.py.

Uses mock agents + embedding; no live Ollama required.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from cog_rag.config import EMBED_DIM
from cog_rag.models import FinalAnswer, Stage1Result
from cog_rag.pipeline import CogRAGPipeline

FAKE_VEC = [0.1] * EMBED_DIM


def _mock_embed(monkeypatch):
    monkeypatch.setattr("cog_rag.storage.qdrant_store._embed", AsyncMock(return_value=FAKE_VEC))


def _make_fake_stage1():
    return Stage1Result(
        theme_answer="Test theme answer.",
        retrieved_themes=[],
        diffused_key_entities=[],
        theme_keywords=["test"],
        entity_keywords=["entity"],
    )


def _make_fake_final():
    return FinalAnswer(
        answer="Test final answer.",
        theme_answer="Test theme answer.",
        sources=["c1"],
        retrieved_entity_count=1,
        retrieved_edge_count=0,
    )


# ---------------------------------------------------------------------------
# bootstrap / reset
# ---------------------------------------------------------------------------


def test_pipeline_bootstrap_creates_collections(pipeline):
    from cog_rag.config import ALL_COLLECTIONS
    for name in ALL_COLLECTIONS:
        assert pipeline._store._client.collection_exists(name)


def test_pipeline_reset_recreates_collections(pipeline):
    from cog_rag.config import ALL_COLLECTIONS
    pipeline.reset()
    for name in ALL_COLLECTIONS:
        assert pipeline._store._client.collection_exists(name)


# ---------------------------------------------------------------------------
# index_document
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_index_document_returns_chunk_count(pipeline, sample_text, monkeypatch):
    """index_document should return dict with chunk_count and doc_id."""
    _mock_embed(monkeypatch)

    with (
        patch("cog_rag.indexing.theme_graph._theme_agent") as mock_theme,
        patch("cog_rag.indexing.theme_graph._key_entity_agent") as mock_ke,
        patch("cog_rag.indexing.entity_graph._entity_agent") as mock_entity,
        patch("cog_rag.indexing.entity_graph._low_edge_agent") as mock_low,
        patch("cog_rag.indexing.entity_graph._high_edge_agent") as mock_high,
    ):
        from cog_rag.models import (
            KeyEntityExtractionResult,
            EntityExtractionResult,
            ThemeExtractionResult,
            LowOrderEdgeExtractionResult,
            HighOrderEdgeExtractionResult,
        )

        def _r(output):
            m = MagicMock()
            m.output = output
            return m

        mock_theme.run = AsyncMock(return_value=_r(
            ThemeExtractionResult(theme="T", theme_summary="S")
        ))
        mock_ke.run = AsyncMock(return_value=_r(
            KeyEntityExtractionResult(entities=[])
        ))
        mock_entity.run = AsyncMock(return_value=_r(
            EntityExtractionResult(entities=[])
        ))
        mock_low.run = AsyncMock(return_value=_r(
            LowOrderEdgeExtractionResult(relations=[])
        ))
        mock_high.run = AsyncMock(return_value=_r(
            HighOrderEdgeExtractionResult(associations=[])
        ))

        result = await pipeline.index_document(sample_text, "test_doc")

    assert result["doc_id"] == "test_doc"
    assert result["chunk_count"] >= 1


@pytest.mark.asyncio
async def test_index_document_raises_on_empty_text(pipeline):
    with pytest.raises(ValueError, match="empty"):
        await pipeline.index_document("", "doc1")
    with pytest.raises(ValueError, match="empty"):
        await pipeline.index_document("   ", "doc1")


@pytest.mark.asyncio
async def test_index_document_custom_chunk_size(pipeline, monkeypatch):
    """Custom chunk_size and chunk_overlap should be respected."""
    _mock_embed(monkeypatch)

    text = "X" * 200

    with (
        patch("cog_rag.indexing.theme_graph._theme_agent") as mock_theme,
        patch("cog_rag.indexing.theme_graph._key_entity_agent") as mock_ke,
        patch("cog_rag.indexing.entity_graph._entity_agent") as mock_entity,
        patch("cog_rag.indexing.entity_graph._low_edge_agent"),
        patch("cog_rag.indexing.entity_graph._high_edge_agent"),
    ):
        from cog_rag.models import (
            KeyEntityExtractionResult,
            EntityExtractionResult,
            ThemeExtractionResult,
        )

        def _r(output):
            m = MagicMock()
            m.output = output
            return m

        mock_theme.run = AsyncMock(return_value=_r(
            ThemeExtractionResult(theme="T", theme_summary="S")
        ))
        mock_ke.run = AsyncMock(return_value=_r(KeyEntityExtractionResult(entities=[])))
        mock_entity.run = AsyncMock(return_value=_r(EntityExtractionResult(entities=[])))

        result = await pipeline.index_document(text, "d", chunk_size=100, chunk_overlap=10)

    # 200 chars / (100-10) step = at least 2 chunks.
    assert result["chunk_count"] >= 2


# ---------------------------------------------------------------------------
# query
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_query_raises_on_empty_question(pipeline):
    with pytest.raises(ValueError, match="empty"):
        await pipeline.query("")
    with pytest.raises(ValueError, match="empty"):
        await pipeline.query("   ")


@pytest.mark.asyncio
async def test_query_returns_final_answer(pipeline, monkeypatch):
    """pipeline.query should return a FinalAnswer by calling stage1 + stage2."""
    _mock_embed(monkeypatch)

    fake_stage1 = _make_fake_stage1()
    fake_final = _make_fake_final()

    with (
        patch("cog_rag.pipeline.stage1_retrieve", new=AsyncMock(return_value=fake_stage1)),
        patch("cog_rag.pipeline.stage2_retrieve", new=AsyncMock(return_value=fake_final)),
    ):
        result = await pipeline.query("What did Marie Curie discover?")

    assert isinstance(result, FinalAnswer)
    assert result.answer == "Test final answer."
