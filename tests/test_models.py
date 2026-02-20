"""Tests for models.py — all three groups."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from cog_rag.models import (
    # Group A
    EntityExtractionResult,
    EntityItem,
    FinalAnswer,
    HighOrderEdgeExtractionResult,
    HighOrderEdgeItem,
    KeyEntityExtractionResult,
    KeyEntityItem,
    LowOrderEdgeExtractionResult,
    LowOrderEdgeItem,
    QueryKeywordExtractionResult,
    Stage1Result,
    ThemeExtractionResult,
    # Group B
    EntityPayload,
    HighEdgePayload,
    KeyEntityPayload,
    LowEdgePayload,
    ThemePayload,
    # Group C
    RetrievedEntity,
    RetrievedHighEdge,
    RetrievedKeyEntity,
    RetrievedLowEdge,
    RetrievedTheme,
)


# ---------------------------------------------------------------------------
# Group A
# ---------------------------------------------------------------------------


def test_theme_extraction_result():
    t = ThemeExtractionResult(theme="Radioactivity", theme_summary="Study of radioactive decay.")
    assert t.theme == "Radioactivity"


def test_key_entity_item_importance_bounds():
    with pytest.raises(ValidationError):
        KeyEntityItem(name="X", description="desc", importance=1.5)
    with pytest.raises(ValidationError):
        KeyEntityItem(name="X", description="desc", importance=-0.1)


def test_key_entity_item_valid():
    e = KeyEntityItem(name="Curie", description="Physicist", importance=0.9)
    assert e.importance == 0.9


def test_entity_item_type_literal():
    e = EntityItem(name="Paris", entity_type="location", description="Capital of France")
    assert e.entity_type == "location"
    with pytest.raises(ValidationError):
        EntityItem(name="X", entity_type="robot", description="desc")


def test_low_order_edge_direction_literal():
    e = LowOrderEdgeItem(
        entity_a="A", entity_b="B", relation="collaborates_with", direction="bidirectional"
    )
    assert e.direction == "bidirectional"
    with pytest.raises(ValidationError):
        LowOrderEdgeItem(entity_a="A", entity_b="B", relation="r", direction="unknown")


def test_high_order_edge_min_length():
    with pytest.raises(ValidationError):
        HighOrderEdgeItem(
            entities=["A", "B"],  # only 2, min_length=3
            association="assoc",
            association_type="co_occurrence",
        )


def test_high_order_edge_valid():
    e = HighOrderEdgeItem(
        entities=["A", "B", "C"],
        association="shared goal",
        association_type="thematic",
    )
    assert len(e.entities) == 3


def test_query_keyword_extraction():
    r = QueryKeywordExtractionResult(
        theme_keywords=["radioactivity", "physics"],
        entity_keywords=["Marie Curie"],
    )
    assert "radioactivity" in r.theme_keywords


# ---------------------------------------------------------------------------
# Group B
# ---------------------------------------------------------------------------


def test_theme_payload_model_dump():
    p = ThemePayload(
        theme="Science",
        theme_summary="About science",
        chunk_id="c1",
        chunk_text="Some text",
        key_entities=["Curie"],
    )
    d = p.model_dump()
    assert d["chunk_id"] == "c1"
    assert d["key_entities"] == ["Curie"]


def test_low_edge_payload_entities_list():
    p = LowEdgePayload(
        entity_a="Marie Curie",
        entity_b="Pierre Curie",
        entities=["Marie Curie", "Pierre Curie"],
        relation="married_to",
        direction="bidirectional",
        chunk_id="c1",
    )
    assert "Marie Curie" in p.entities


def test_high_edge_payload_model_dump():
    p = HighEdgePayload(
        entities=["A", "B", "C"],
        association="co-discovered radium",
        association_type="causal",
        chunk_id="c1",
    )
    d = p.model_dump()
    assert d["association_type"] == "causal"


# ---------------------------------------------------------------------------
# Group C
# ---------------------------------------------------------------------------


def test_retrieved_theme_default_score():
    t = RetrievedTheme(
        point_id="pid",
        theme="T",
        theme_summary="S",
        chunk_id="c",
        chunk_text="txt",
        key_entities=[],
    )
    assert t.score == 0.0


def test_stage1_result():
    r = Stage1Result(
        theme_answer="The answer",
        retrieved_themes=[],
        diffused_key_entities=[],
        theme_keywords=["kw"],
        entity_keywords=[],
    )
    assert r.theme_answer == "The answer"


def test_final_answer():
    fa = FinalAnswer(
        answer="Final",
        theme_answer="Theme",
        sources=["c1", "c2"],
        retrieved_entity_count=3,
        retrieved_edge_count=2,
    )
    assert fa.retrieved_entity_count == 3
