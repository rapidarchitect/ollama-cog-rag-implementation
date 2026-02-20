"""Tests for retrieval/stage1_theme.py.

Mocks agents + embedding so no live services required.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from cog_rag.config import EMBED_DIM
from cog_rag.models import (
    KeyEntityPayload,
    QueryKeywordExtractionResult,
    RetrievedTheme,
    ThemePayload,
)
from cog_rag.retrieval.stage1_theme import (
    _deduplicate_themes,
    _format_theme_context,
    stage1_retrieve,
)

FAKE_VEC = [0.1] * EMBED_DIM


def _mock_embed(monkeypatch):
    monkeypatch.setattr("cog_rag.storage.qdrant_store._embed", AsyncMock(return_value=FAKE_VEC))


def _kw_result(theme_kws=None, entity_kws=None):
    r = MagicMock()
    r.output = QueryKeywordExtractionResult(
        theme_keywords=theme_kws or ["science"],
        entity_keywords=entity_kws or ["Marie Curie"],
    )
    return r


def _theme_answer_result(answer="Science is important."):
    r = MagicMock()

    class _Out:
        pass

    out = _Out()
    out.answer = answer
    out.confidence = 0.9
    r.output = out
    return r


# ---------------------------------------------------------------------------
# Unit tests for helpers
# ---------------------------------------------------------------------------


def test_deduplicate_themes_deduplicates():
    t = RetrievedTheme(
        point_id="p1", score=0.9, theme="T", theme_summary="S",
        chunk_id="c1", chunk_text="txt", key_entities=[],
    )
    dupes = [t, t, t]
    result = _deduplicate_themes(dupes, limit=10)
    assert len(result) == 1


def test_deduplicate_themes_sorted_by_score():
    themes = [
        RetrievedTheme(point_id=f"p{i}", score=float(i), theme=f"T{i}",
                       theme_summary="S", chunk_id="c", chunk_text="", key_entities=[])
        for i in range(3)
    ]
    result = _deduplicate_themes(themes, limit=10)
    assert result[0].score == 2.0


def test_deduplicate_themes_limit_respected():
    themes = [
        RetrievedTheme(point_id=f"p{i}", score=float(i), theme="T",
                       theme_summary="S", chunk_id="c", chunk_text="", key_entities=[])
        for i in range(10)
    ]
    result = _deduplicate_themes(themes, limit=3)
    assert len(result) == 3


def test_format_theme_context_contains_theme():
    t = RetrievedTheme(
        point_id="p1", score=0.9, theme="Radioactivity", theme_summary="Study of decay.",
        chunk_id="c1", chunk_text="Marie Curie discovered radium.", key_entities=["Radium"],
    )
    ctx = _format_theme_context([t], [])
    assert "Radioactivity" in ctx
    assert "Study of decay." in ctx
    assert "Marie Curie" in ctx


# ---------------------------------------------------------------------------
# Integration-style tests (mocked agents + store)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stage1_retrieve_returns_stage1result(store, monkeypatch):
    """stage1_retrieve should return a Stage1Result with correct fields."""
    _mock_embed(monkeypatch)

    # Pre-populate the store with a theme.
    t_payload = ThemePayload(
        theme="Physics",
        theme_summary="The study of matter.",
        chunk_id="c1",
        chunk_text="Marie Curie discovered radium.",
        key_entities=["Marie Curie", "Radium"],
    )
    theme_id = await store.upsert_theme(t_payload)
    await store.upsert_key_entity(
        KeyEntityPayload(
            entity="Marie Curie",
            description="Physicist",
            importance=0.95,
            theme_id=theme_id,
            chunk_id="c1",
        )
    )

    with (
        patch("cog_rag.retrieval.stage1_theme._keyword_agent") as mock_kw,
        patch("cog_rag.retrieval.stage1_theme._theme_answer_agent") as mock_ans,
    ):
        mock_kw.run = AsyncMock(return_value=_kw_result(["physics"], ["Marie Curie"]))
        mock_ans.run = AsyncMock(return_value=_theme_answer_result("Physics is the study of matter."))

        from cog_rag.retrieval.stage1_theme import stage1_retrieve
        result = await stage1_retrieve("What did Marie Curie study?", store)

    assert result.theme_answer == "Physics is the study of matter."
    assert result.theme_keywords == ["physics"]
    assert result.entity_keywords == ["Marie Curie"]
    assert len(result.retrieved_themes) >= 1
    assert len(result.diffused_key_entities) >= 1


@pytest.mark.asyncio
async def test_stage1_retrieve_empty_store(store, monkeypatch):
    """stage1_retrieve on empty store should return Stage1Result with empty lists."""
    _mock_embed(monkeypatch)

    with (
        patch("cog_rag.retrieval.stage1_theme._keyword_agent") as mock_kw,
        patch("cog_rag.retrieval.stage1_theme._theme_answer_agent") as mock_ans,
    ):
        mock_kw.run = AsyncMock(return_value=_kw_result())
        mock_ans.run = AsyncMock(return_value=_theme_answer_result("I don't know."))

        result = await stage1_retrieve("What happened?", store)

    assert isinstance(result.theme_answer, str)
    assert result.retrieved_themes == []
    assert result.diffused_key_entities == []
