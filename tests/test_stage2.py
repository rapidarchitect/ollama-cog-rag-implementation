"""Tests for retrieval/stage2_entity.py.

Mocks agents + embedding so no live services required.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from cog_rag.config import EMBED_DIM
from cog_rag.models import (
    EntityPayload,
    FinalAnswer,
    HighEdgePayload,
    LowEdgePayload,
    Stage1Result,
)
from cog_rag.retrieval.stage2_entity import (
    _deduplicate_entities,
    _format_full_context,
    stage2_retrieve,
)

FAKE_VEC = [0.1] * EMBED_DIM


def _mock_embed(monkeypatch):
    monkeypatch.setattr("cog_rag.storage.qdrant_store._embed", AsyncMock(return_value=FAKE_VEC))


def _make_stage1(entity_kws=None) -> Stage1Result:
    return Stage1Result(
        theme_answer="Marie Curie discovered radium.",
        retrieved_themes=[],
        diffused_key_entities=[],
        theme_keywords=["radioactivity"],
        entity_keywords=entity_kws or ["Marie Curie"],
    )


def _align_result(aligned="Marie Curie physicist"):
    r = MagicMock()

    class _Out:
        pass

    out = _Out()
    out.aligned_query = aligned
    r.output = out
    return r


def _final_result(answer="Radium was discovered by Marie Curie."):
    r = MagicMock()

    class _Out:
        pass

    out = _Out()
    out.answer = answer
    out.reasoning = "Based on the context."
    r.output = out
    return r


# ---------------------------------------------------------------------------
# Unit tests for helpers
# ---------------------------------------------------------------------------


def test_deduplicate_entities_deduplicates():
    from cog_rag.models import RetrievedEntity
    e = RetrievedEntity(point_id="p1", entity="A", entity_type="person",
                        description="desc", chunk_id="c1", score=0.9)
    result = _deduplicate_entities([e, e, e], limit=10)
    assert len(result) == 1


def test_deduplicate_entities_sorted_by_score():
    from cog_rag.models import RetrievedEntity
    entities = [
        RetrievedEntity(point_id=f"p{i}", entity="A", entity_type="person",
                        description="d", chunk_id="c", score=float(i))
        for i in range(5)
    ]
    result = _deduplicate_entities(entities, limit=10)
    assert result[0].score == 4.0


def test_format_full_context_includes_all_sections(monkeypatch):
    from cog_rag.models import RetrievedEntity, RetrievedHighEdge, RetrievedLowEdge
    stage1 = _make_stage1()
    entity = RetrievedEntity(
        point_id="p1", entity="Radium", entity_type="concept",
        description="Radioactive element", chunk_id="c1", score=0.9,
    )
    low_edge = RetrievedLowEdge(
        point_id="l1", entity_a="Marie Curie", entity_b="Radium",
        relation="discovered", chunk_id="c1",
    )
    high_edge = RetrievedHighEdge(
        point_id="h1", entities=["Marie Curie", "Pierre Curie", "Radium"],
        association="co-discovered radium", association_type="causal", chunk_id="c1",
    )
    ctx = _format_full_context(stage1, [entity], [low_edge], [high_edge])
    assert "[Theme Answer]" in ctx
    assert "[Entity]" in ctx
    assert "[Relation]" in ctx
    assert "[Association/causal]" in ctx


# ---------------------------------------------------------------------------
# Integration-style tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stage2_retrieve_returns_final_answer(store, monkeypatch):
    """stage2_retrieve should return a FinalAnswer."""
    _mock_embed(monkeypatch)

    # Pre-populate entities.
    await store.upsert_entity(
        EntityPayload(
            entity="Marie Curie",
            entity_type="person",
            description="Pioneering physicist",
            chunk_id="c1",
        )
    )
    await store.upsert_low_edge(
        LowEdgePayload(
            entity_a="Marie Curie",
            entity_b="Radium",
            entities=["Marie Curie", "Radium"],
            relation="discovered",
            direction="a_to_b",
            chunk_id="c1",
        )
    )

    stage1 = _make_stage1(entity_kws=["Marie Curie"])

    with (
        patch("cog_rag.retrieval.stage2_entity._align_agent") as mock_align,
        patch("cog_rag.retrieval.stage2_entity._final_agent") as mock_final,
    ):
        mock_align.run = AsyncMock(return_value=_align_result())
        mock_final.run = AsyncMock(return_value=_final_result())

        result = await stage2_retrieve("Who discovered radium?", stage1, store)

    assert isinstance(result, FinalAnswer)
    assert result.answer == "Radium was discovered by Marie Curie."
    assert result.theme_answer == "Marie Curie discovered radium."
    assert result.retrieved_entity_count >= 1


@pytest.mark.asyncio
async def test_stage2_retrieve_empty_entity_keywords(store, monkeypatch):
    """When entity_keywords is empty, falls back to the query itself."""
    _mock_embed(monkeypatch)

    stage1 = _make_stage1(entity_kws=[])

    with (
        patch("cog_rag.retrieval.stage2_entity._align_agent") as mock_align,
        patch("cog_rag.retrieval.stage2_entity._final_agent") as mock_final,
    ):
        mock_align.run = AsyncMock(return_value=_align_result())
        mock_final.run = AsyncMock(return_value=_final_result())

        result = await stage2_retrieve("question", stage1, store)

    assert isinstance(result, FinalAnswer)


@pytest.mark.asyncio
async def test_stage2_sources_collected(store, monkeypatch):
    """sources list should contain all chunk_ids encountered during retrieval."""
    _mock_embed(monkeypatch)

    await store.upsert_entity(
        EntityPayload(
            entity="X",
            entity_type="concept",
            description="desc",
            chunk_id="chunk_abc",
        )
    )

    stage1 = _make_stage1(entity_kws=["X"])

    with (
        patch("cog_rag.retrieval.stage2_entity._align_agent") as mock_align,
        patch("cog_rag.retrieval.stage2_entity._final_agent") as mock_final,
    ):
        mock_align.run = AsyncMock(return_value=_align_result("X concept"))
        mock_final.run = AsyncMock(return_value=_final_result())

        result = await stage2_retrieve("question", stage1, store)

    assert "chunk_abc" in result.sources
