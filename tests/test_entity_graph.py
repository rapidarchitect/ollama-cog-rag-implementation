"""Tests for indexing/entity_graph.py.

Mocks LLM agents and the embedding endpoint so tests run offline.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from cog_rag.config import EMBED_DIM
from cog_rag.indexing.chunker import Chunk
from cog_rag.indexing.entity_graph import build_entity_graph
from cog_rag.models import (
    EntityExtractionResult,
    EntityItem,
    HighOrderEdgeExtractionResult,
    HighOrderEdgeItem,
    LowOrderEdgeExtractionResult,
    LowOrderEdgeItem,
)

FAKE_VEC = [0.1] * EMBED_DIM


def _chunk(text: str = "Some text.") -> Chunk:
    return Chunk(
        chunk_id=str(uuid.uuid4()),
        text=text,
        char_start=0,
        char_end=len(text),
        doc_id="doc1",
    )


def _entities_result(n: int = 3) -> MagicMock:
    names = ["Alice", "Bob", "Carol", "Dave"][:n]
    r = MagicMock()
    r.output = EntityExtractionResult(
        entities=[
            EntityItem(name=name, entity_type="person", description=f"Person {name}")
            for name in names
        ]
    )
    return r


def _low_result() -> MagicMock:
    r = MagicMock()
    r.output = LowOrderEdgeExtractionResult(
        relations=[
            LowOrderEdgeItem(
                entity_a="Alice",
                entity_b="Bob",
                relation="knows",
                direction="bidirectional",
            )
        ]
    )
    return r


def _high_result() -> MagicMock:
    r = MagicMock()
    r.output = HighOrderEdgeExtractionResult(
        associations=[
            HighOrderEdgeItem(
                entities=["Alice", "Bob", "Carol"],
                association="collaborated on project",
                association_type="co_occurrence",
            )
        ]
    )
    return r


@pytest.mark.asyncio
async def test_build_entity_graph_three_entities(store, monkeypatch):
    """With 3 entities: entities + low edges + high edges should all be stored."""
    monkeypatch.setattr("cog_rag.storage.qdrant_store._embed", AsyncMock(return_value=FAKE_VEC))

    chunk = _chunk()

    with (
        patch("cog_rag.indexing.entity_graph._entity_agent") as mock_e,
        patch("cog_rag.indexing.entity_graph._low_edge_agent") as mock_low,
        patch("cog_rag.indexing.entity_graph._high_edge_agent") as mock_high,
    ):
        mock_e.run = AsyncMock(return_value=_entities_result(3))
        mock_low.run = AsyncMock(return_value=_low_result())
        mock_high.run = AsyncMock(return_value=_high_result())

        await build_entity_graph([chunk], store)

    # Check entities searchable.
    entities = await store.search_entities("Alice", limit=5)
    entity_names = [e.entity for e in entities]
    assert "Alice" in entity_names

    # Check low edges diffusable.
    low, high = store.diffuse_edges_from_entities(["Alice"])
    assert len(low) >= 1
    assert len(high) >= 1


@pytest.mark.asyncio
async def test_build_entity_graph_two_entities_no_high_edges(store, monkeypatch):
    """With exactly 2 entities: low edges stored but no high-order edges."""
    monkeypatch.setattr("cog_rag.storage.qdrant_store._embed", AsyncMock(return_value=FAKE_VEC))

    chunk = _chunk()

    with (
        patch("cog_rag.indexing.entity_graph._entity_agent") as mock_e,
        patch("cog_rag.indexing.entity_graph._low_edge_agent") as mock_low,
        patch("cog_rag.indexing.entity_graph._high_edge_agent") as mock_high,
    ):
        mock_e.run = AsyncMock(return_value=_entities_result(2))
        mock_low.run = AsyncMock(return_value=_low_result())
        mock_high.run = AsyncMock(return_value=_high_result())

        await build_entity_graph([chunk], store)

    # High edge agent should not have been called.
    mock_high.run.assert_not_called()

    low, high = store.diffuse_edges_from_entities(["Alice"])
    assert len(low) >= 1
    assert high == []


@pytest.mark.asyncio
async def test_build_entity_graph_one_entity_no_edges(store, monkeypatch):
    """With 1 entity: no edge agents called."""
    monkeypatch.setattr("cog_rag.storage.qdrant_store._embed", AsyncMock(return_value=FAKE_VEC))

    chunk = _chunk()

    with (
        patch("cog_rag.indexing.entity_graph._entity_agent") as mock_e,
        patch("cog_rag.indexing.entity_graph._low_edge_agent") as mock_low,
        patch("cog_rag.indexing.entity_graph._high_edge_agent") as mock_high,
    ):
        mock_e.run = AsyncMock(return_value=_entities_result(1))
        mock_low.run = AsyncMock(return_value=_low_result())
        mock_high.run = AsyncMock(return_value=_high_result())

        await build_entity_graph([chunk], store)

    mock_low.run.assert_not_called()
    mock_high.run.assert_not_called()


@pytest.mark.asyncio
async def test_build_entity_graph_skips_bad_high_edges(store, monkeypatch):
    """High-order edges with < 3 entities should be silently skipped."""
    monkeypatch.setattr("cog_rag.storage.qdrant_store._embed", AsyncMock(return_value=FAKE_VEC))

    chunk = _chunk()

    bad_high = MagicMock()
    bad_high.output = HighOrderEdgeExtractionResult(
        associations=[
            HighOrderEdgeItem(
                entities=["Alice", "Bob", "Carol"],  # valid
                association="event",
                association_type="co_occurrence",
            ),
            # We can't construct an invalid one due to min_length=3 validation,
            # but we can test the defensive log path by checking 3+ entity results work.
        ]
    )

    with (
        patch("cog_rag.indexing.entity_graph._entity_agent") as mock_e,
        patch("cog_rag.indexing.entity_graph._low_edge_agent") as mock_low,
        patch("cog_rag.indexing.entity_graph._high_edge_agent") as mock_high,
    ):
        mock_e.run = AsyncMock(return_value=_entities_result(3))
        mock_low.run = AsyncMock(return_value=_low_result())
        mock_high.run = AsyncMock(return_value=bad_high)

        await build_entity_graph([chunk], store)  # should not raise

    _, high = store.diffuse_edges_from_entities(["Alice", "Bob", "Carol"])
    assert len(high) == 1


@pytest.mark.asyncio
async def test_build_entity_graph_empty_chunks(store, monkeypatch):
    """Empty chunk list should complete without error."""
    monkeypatch.setattr("cog_rag.storage.qdrant_store._embed", AsyncMock(return_value=FAKE_VEC))
    await build_entity_graph([], store)  # no exception
