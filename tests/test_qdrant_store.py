"""Tests for storage/qdrant_store.py.

Mocks the Ollama embedding endpoint so tests run without a live Ollama instance.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from cog_rag.config import EMBED_DIM
from cog_rag.models import (
    EntityPayload,
    HighEdgePayload,
    KeyEntityPayload,
    LowEdgePayload,
    ThemePayload,
)
from cog_rag.storage import QdrantStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

FAKE_VEC = [0.1] * EMBED_DIM


def _mock_embed(monkeypatch):
    """Patch _embed to return FAKE_VEC without hitting Ollama."""
    mock = AsyncMock(return_value=FAKE_VEC)
    monkeypatch.setattr("cog_rag.storage.qdrant_store._embed", mock)
    return mock


# ---------------------------------------------------------------------------
# bootstrap_collections
# ---------------------------------------------------------------------------


def test_bootstrap_creates_collections(store):
    """All five collections should exist after bootstrap."""
    from cog_rag.config import ALL_COLLECTIONS
    for name in ALL_COLLECTIONS:
        assert store._client.collection_exists(name), f"Collection {name} missing"


def test_bootstrap_is_idempotent(store):
    """Calling bootstrap twice must not raise."""
    store.bootstrap_collections()  # second call


# ---------------------------------------------------------------------------
# upsert_theme
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_upsert_theme_returns_uuid(store, monkeypatch):
    _mock_embed(monkeypatch)
    payload = ThemePayload(
        theme="Test Theme",
        theme_summary="Summary",
        chunk_id="c1",
        chunk_text="some text",
        key_entities=["Entity A"],
    )
    point_id = await store.upsert_theme(payload)
    assert isinstance(point_id, str)
    assert len(point_id) == 36  # UUID format


@pytest.mark.asyncio
async def test_upsert_theme_searchable(store, monkeypatch):
    _mock_embed(monkeypatch)
    payload = ThemePayload(
        theme="Radioactivity",
        theme_summary="Study of radioactive decay",
        chunk_id="c1",
        chunk_text="Marie Curie discovered radium.",
        key_entities=["Radium", "Marie Curie"],
    )
    point_id = await store.upsert_theme(payload)
    results = await store.search_themes("radioactivity research", limit=5)
    assert any(r.point_id == point_id for r in results)


# ---------------------------------------------------------------------------
# upsert_key_entity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_upsert_key_entity_and_diffuse(store, monkeypatch):
    _mock_embed(monkeypatch)
    # First insert a theme
    t_payload = ThemePayload(
        theme="Physics",
        theme_summary="Physics summary",
        chunk_id="c1",
        chunk_text="text",
        key_entities=[],
    )
    theme_id = await store.upsert_theme(t_payload)

    ke_payload = KeyEntityPayload(
        entity="Marie Curie",
        description="Pioneering physicist",
        importance=0.95,
        theme_id=theme_id,
        chunk_id="c1",
    )
    await store.upsert_key_entity(ke_payload)

    entities = store.diffuse_key_entities_from_theme(theme_id)
    assert len(entities) == 1
    assert entities[0].entity == "Marie Curie"
    assert entities[0].theme_id == theme_id


# ---------------------------------------------------------------------------
# upsert_entity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_upsert_entity_searchable(store, monkeypatch):
    _mock_embed(monkeypatch)
    payload = EntityPayload(
        entity="Radium",
        entity_type="concept",
        description="Radioactive element",
        chunk_id="c1",
    )
    point_id = await store.upsert_entity(payload)
    results = await store.search_entities("radioactive element", limit=5)
    assert any(r.point_id == point_id for r in results)


# ---------------------------------------------------------------------------
# upsert_low_edge + diffuse_edges_from_entities
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_upsert_low_edge_and_diffuse(store, monkeypatch):
    _mock_embed(monkeypatch)
    payload = LowEdgePayload(
        entity_a="Marie Curie",
        entity_b="Pierre Curie",
        entities=["Marie Curie", "Pierre Curie"],
        relation="married_to",
        direction="bidirectional",
        chunk_id="c1",
    )
    await store.upsert_low_edge(payload)

    low, high = store.diffuse_edges_from_entities(["Marie Curie"])
    assert len(low) >= 1
    assert any(e.entity_a == "Marie Curie" or e.entity_b == "Marie Curie" for e in low)
    assert high == []


# ---------------------------------------------------------------------------
# upsert_high_edge + diffuse_edges_from_entities
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_upsert_high_edge_and_diffuse(store, monkeypatch):
    _mock_embed(monkeypatch)
    payload = HighEdgePayload(
        entities=["Marie Curie", "Pierre Curie", "Radium"],
        association="co-discovered radium",
        association_type="causal",
        chunk_id="c1",
    )
    await store.upsert_high_edge(payload)

    low, high = store.diffuse_edges_from_entities(["Radium"])
    assert len(high) >= 1
    assert any("Radium" in e.entities for e in high)


# ---------------------------------------------------------------------------
# diffuse_edges_from_entities — empty input guard
# ---------------------------------------------------------------------------


def test_diffuse_edges_empty_entity_list(store):
    low, high = store.diffuse_edges_from_entities([])
    assert low == []
    assert high == []


# ---------------------------------------------------------------------------
# get_chunks_by_ids
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_chunks_by_ids(store, monkeypatch):
    _mock_embed(monkeypatch)
    payload = ThemePayload(
        theme="T",
        theme_summary="S",
        chunk_id="unique_chunk_99",
        chunk_text="The chunk text here.",
        key_entities=[],
    )
    await store.upsert_theme(payload)
    texts = store.get_chunks_by_ids(["unique_chunk_99"])
    assert "The chunk text here." in texts


def test_get_chunks_by_ids_empty(store):
    assert store.get_chunks_by_ids([]) == []


# ---------------------------------------------------------------------------
# delete_all_collections
# ---------------------------------------------------------------------------


def test_delete_all_collections(store):
    from cog_rag.config import ALL_COLLECTIONS
    store.delete_all_collections()
    for name in ALL_COLLECTIONS:
        assert not store._client.collection_exists(name)


# ---------------------------------------------------------------------------
# _embed dimension mismatch guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_embed_dimension_mismatch_raises(monkeypatch):
    """_embed should raise RuntimeError if ollama returns wrong dimension."""
    from cog_rag.storage.qdrant_store import _embed
    import httpx

    bad_vec = [0.1] * 5  # wrong dimension

    async def mock_post(*args, **kwargs):
        class FakeResp:
            def raise_for_status(self):
                pass
            def json(self):
                return {"embedding": bad_vec}
        return FakeResp()

    # Patch the httpx.AsyncClient.post method
    monkeypatch.setattr("httpx.AsyncClient.post", mock_post)

    with pytest.raises(RuntimeError, match="Embedding dimension mismatch"):
        await _embed("test text")
