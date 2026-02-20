"""Tests for config.py."""

from __future__ import annotations

import pytest

from cog_rag.config import (
    ALL_COLLECTIONS,
    COLLECTION_ENTITIES,
    COLLECTION_HIGH_EDGES,
    COLLECTION_KEY_ENTITIES,
    COLLECTION_LOW_EDGES,
    COLLECTION_THEMES,
    EMBED_DIM,
    Settings,
    settings,
)


def test_embed_dim():
    assert EMBED_DIM == 768


def test_collection_names_are_unique():
    assert len(ALL_COLLECTIONS) == len(set(ALL_COLLECTIONS))


def test_all_collections_contains_five():
    assert len(ALL_COLLECTIONS) == 5


def test_all_collections_members():
    assert COLLECTION_THEMES in ALL_COLLECTIONS
    assert COLLECTION_KEY_ENTITIES in ALL_COLLECTIONS
    assert COLLECTION_ENTITIES in ALL_COLLECTIONS
    assert COLLECTION_LOW_EDGES in ALL_COLLECTIONS
    assert COLLECTION_HIGH_EDGES in ALL_COLLECTIONS


def test_settings_defaults():
    s = Settings()
    assert s.llm_model == "kimi-k2.5:cloud"
    # embed_model may be overridden by .env (e.g. embeddinggemma:latest); just check non-empty.
    assert isinstance(s.embed_model, str) and s.embed_model
    assert s.qdrant_path == ":memory:"
    assert s.chunk_size == 512
    assert s.chunk_overlap == 64
    assert s.theme_retrieval_limit == 5
    assert s.entity_retrieval_limit == 10
    assert s.edge_diffusion_limit == 15


def test_settings_singleton_is_settings_instance():
    assert isinstance(settings, Settings)


def test_settings_env_override(monkeypatch):
    monkeypatch.setenv("COG_RAG_CHUNK_SIZE", "256")
    s = Settings()
    assert s.chunk_size == 256


def test_build_llm_model_returns_model():
    """build_llm_model should return an object without raising."""
    from cog_rag.config import build_llm_model
    model = build_llm_model()
    assert model is not None
