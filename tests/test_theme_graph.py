"""Tests for indexing/theme_graph.py.

Mocks both the LLM agents and the embedding endpoint so tests are offline.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from cog_rag.config import EMBED_DIM
from cog_rag.indexing.chunker import Chunk
from cog_rag.indexing.theme_graph import build_theme_graph
from cog_rag.models import (
    KeyEntityExtractionResult,
    KeyEntityItem,
    ThemeExtractionResult,
)

FAKE_VEC = [0.1] * EMBED_DIM


def _make_chunk(text: str = "Some text.", doc_id: str = "doc1") -> Chunk:
    import uuid
    return Chunk(
        chunk_id=str(uuid.uuid4()),
        text=text,
        char_start=0,
        char_end=len(text),
        doc_id=doc_id,
    )


def _make_theme_result() -> MagicMock:
    result = MagicMock()
    result.output = ThemeExtractionResult(
        theme="Science",
        theme_summary="The study of natural phenomena.",
    )
    return result


def _make_key_entity_result() -> MagicMock:
    result = MagicMock()
    result.output = KeyEntityExtractionResult(
        entities=[
            KeyEntityItem(name="Marie Curie", description="Physicist", importance=0.9),
            KeyEntityItem(name="Radium", description="Element", importance=0.7),
        ]
    )
    return result


@pytest.mark.asyncio
async def test_build_theme_graph_returns_mapping(store, monkeypatch):
    """build_theme_graph should return chunk_id → theme_point_id mapping."""
    monkeypatch.setattr("cog_rag.storage.qdrant_store._embed", AsyncMock(return_value=FAKE_VEC))

    chunk = _make_chunk()

    with (
        patch("cog_rag.indexing.theme_graph._theme_agent") as mock_theme,
        patch("cog_rag.indexing.theme_graph._key_entity_agent") as mock_ke,
    ):
        mock_theme.run = AsyncMock(return_value=_make_theme_result())
        mock_ke.run = AsyncMock(return_value=_make_key_entity_result())

        mapping = await build_theme_graph([chunk], store)

    assert chunk.chunk_id in mapping
    theme_point_id = mapping[chunk.chunk_id]
    assert isinstance(theme_point_id, str)
    assert len(theme_point_id) == 36


@pytest.mark.asyncio
async def test_build_theme_graph_multiple_chunks(store, monkeypatch):
    """One theme point per chunk should be created."""
    monkeypatch.setattr("cog_rag.storage.qdrant_store._embed", AsyncMock(return_value=FAKE_VEC))

    chunks = [_make_chunk(f"Text {i}") for i in range(3)]

    with (
        patch("cog_rag.indexing.theme_graph._theme_agent") as mock_theme,
        patch("cog_rag.indexing.theme_graph._key_entity_agent") as mock_ke,
    ):
        mock_theme.run = AsyncMock(return_value=_make_theme_result())
        mock_ke.run = AsyncMock(return_value=_make_key_entity_result())

        mapping = await build_theme_graph(chunks, store)

    assert len(mapping) == 3
    assert len(set(mapping.values())) == 3  # all point_ids distinct


@pytest.mark.asyncio
async def test_build_theme_graph_key_entities_stored(store, monkeypatch):
    """Key entities should be retrievable via diffusion after indexing."""
    monkeypatch.setattr("cog_rag.storage.qdrant_store._embed", AsyncMock(return_value=FAKE_VEC))

    chunk = _make_chunk()

    with (
        patch("cog_rag.indexing.theme_graph._theme_agent") as mock_theme,
        patch("cog_rag.indexing.theme_graph._key_entity_agent") as mock_ke,
    ):
        mock_theme.run = AsyncMock(return_value=_make_theme_result())
        mock_ke.run = AsyncMock(return_value=_make_key_entity_result())

        mapping = await build_theme_graph([chunk], store)

    theme_point_id = mapping[chunk.chunk_id]
    key_entities = store.diffuse_key_entities_from_theme(theme_point_id)
    entity_names = [e.entity for e in key_entities]
    assert "Marie Curie" in entity_names
    assert "Radium" in entity_names


@pytest.mark.asyncio
async def test_build_theme_graph_empty_chunks(store, monkeypatch):
    """Empty chunk list should return empty mapping without error."""
    monkeypatch.setattr("cog_rag.storage.qdrant_store._embed", AsyncMock(return_value=FAKE_VEC))
    mapping = await build_theme_graph([], store)
    assert mapping == {}
