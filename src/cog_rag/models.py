"""Data models for Cog-RAG.

Three groups:
  A - LLM extraction outputs (pydantic-ai output_type / result_type)
  B - Qdrant payload models (.model_dump() into point payload)
  C - Retrieval return models
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Group A — LLM extraction outputs
# ---------------------------------------------------------------------------


class ThemeExtractionResult(BaseModel):
    """Dominant narrative theme extracted from a text chunk."""

    theme: str
    theme_summary: str


class KeyEntityItem(BaseModel):
    """A single key entity central to the theme."""

    name: str
    description: str
    importance: float = Field(ge=0.0, le=1.0)


class KeyEntityExtractionResult(BaseModel):
    """Key entities extracted from a chunk relative to its theme."""

    entities: list[KeyEntityItem]


class EntityItem(BaseModel):
    """A fine-grained entity found in a text chunk."""

    name: str
    entity_type: Literal["person", "organization", "event", "location", "concept", "other"]
    description: str


class EntityExtractionResult(BaseModel):
    """All entities extracted from a text chunk."""

    entities: list[EntityItem]


class LowOrderEdgeItem(BaseModel):
    """A binary relation between two entities."""

    entity_a: str
    entity_b: str
    relation: str
    direction: Literal["a_to_b", "b_to_a", "bidirectional"]


class LowOrderEdgeExtractionResult(BaseModel):
    """All pairwise relations extracted from a text chunk."""

    relations: list[LowOrderEdgeItem]


class HighOrderEdgeItem(BaseModel):
    """A higher-order association among three or more entities."""

    entities: list[str] = Field(min_length=3)
    association: str
    association_type: Literal["co_occurrence", "causal", "temporal", "thematic", "other"]


class HighOrderEdgeExtractionResult(BaseModel):
    """All high-order associations extracted from a text chunk."""

    associations: list[HighOrderEdgeItem]


class QueryKeywordExtractionResult(BaseModel):
    """Keywords split from a user query for two-stage retrieval."""

    theme_keywords: list[str]
    entity_keywords: list[str]


# ---------------------------------------------------------------------------
# Group B — Qdrant payload models
# ---------------------------------------------------------------------------


class ThemePayload(BaseModel):
    """Payload stored in COLLECTION_THEMES."""

    theme: str
    theme_summary: str
    chunk_id: str
    chunk_text: str
    key_entities: list[str]


class KeyEntityPayload(BaseModel):
    """Payload stored in COLLECTION_KEY_ENTITIES."""

    entity: str
    description: str
    importance: float
    theme_id: str  # UUID of the parent ThemePayload point
    chunk_id: str


class EntityPayload(BaseModel):
    """Payload stored in COLLECTION_ENTITIES."""

    entity: str
    entity_type: str
    description: str
    chunk_id: str


class LowEdgePayload(BaseModel):
    """Payload stored in COLLECTION_LOW_EDGES."""

    entity_a: str
    entity_b: str
    entities: list[str]  # always [entity_a, entity_b] for MatchAny diffusion
    relation: str
    direction: str
    chunk_id: str


class HighEdgePayload(BaseModel):
    """Payload stored in COLLECTION_HIGH_EDGES."""

    entities: list[str]
    association: str
    association_type: str
    chunk_id: str


# ---------------------------------------------------------------------------
# Group C — Retrieval return models
# ---------------------------------------------------------------------------


class RetrievedTheme(BaseModel):
    """A theme point returned from vector search."""

    point_id: str
    score: float = 0.0
    theme: str
    theme_summary: str
    chunk_id: str
    chunk_text: str
    key_entities: list[str]


class RetrievedKeyEntity(BaseModel):
    """A key entity point returned via payload diffusion from a theme."""

    point_id: str
    entity: str
    description: str
    importance: float
    chunk_id: str
    theme_id: str


class RetrievedEntity(BaseModel):
    """An entity point returned from vector search."""

    point_id: str
    score: float = 0.0
    entity: str
    entity_type: str
    description: str
    chunk_id: str


class RetrievedLowEdge(BaseModel):
    """A low-order (binary) edge returned via payload diffusion."""

    point_id: str
    entity_a: str
    entity_b: str
    relation: str
    chunk_id: str


class RetrievedHighEdge(BaseModel):
    """A high-order edge returned via payload diffusion."""

    point_id: str
    entities: list[str]
    association: str
    association_type: str
    chunk_id: str


class Stage1Result(BaseModel):
    """Output of the first retrieval stage (theme-level)."""

    theme_answer: str
    retrieved_themes: list[RetrievedTheme]
    diffused_key_entities: list[RetrievedKeyEntity]
    theme_keywords: list[str]
    entity_keywords: list[str]


class FinalAnswer(BaseModel):
    """Final answer output of the full two-stage pipeline."""

    answer: str
    theme_answer: str
    sources: list[str]  # chunk_ids
    retrieved_entity_count: int
    retrieved_edge_count: int
