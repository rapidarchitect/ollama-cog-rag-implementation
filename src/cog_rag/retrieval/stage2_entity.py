"""Stage 2 retrieval — entity-level bottom-up search with theme alignment.

Uses the Stage 1 theme answer to rewrite entity keywords, then performs
entity vector search + edge diffusion, and produces the final answer.
"""

from __future__ import annotations

import asyncio
import logging

from pydantic import BaseModel
from pydantic_ai import Agent

from cog_rag.config import build_llm_model, settings
from cog_rag.models import (
    FinalAnswer,
    RetrievedEntity,
    RetrievedHighEdge,
    RetrievedLowEdge,
    Stage1Result,
)
from cog_rag.storage import QdrantStore

logger = logging.getLogger(__name__)

_model = build_llm_model()


class _AlignedEntityQuery(BaseModel):
    aligned_query: str


class _FinalAnswerOutput(BaseModel):
    answer: str
    reasoning: str


_align_agent: Agent[None, _AlignedEntityQuery] = Agent(
    model=_model,
    output_type=_AlignedEntityQuery,
    system_prompt=(
        "You are a query-refinement assistant. Given an entity keyword and a thematic answer "
        "from a prior retrieval stage, rewrite the keyword into a more precise, contextually "
        "aligned search query that will retrieve fine-grained entity information consistent "
        "with the theme."
    ),
    retries=3,
    output_retries=3,
)

_final_agent: Agent[None, _FinalAnswerOutput] = Agent(
    model=_model,
    output_type=_FinalAnswerOutput,
    system_prompt=(
        "You are a question-answering assistant. Given a question and rich context (theme answer, "
        "entities, pairwise relations, and higher-order associations), synthesize a comprehensive, "
        "well-reasoned final answer. Cite specific entities and relations from the context."
    ),
    retries=3,
    output_retries=3,
)


def _format_full_context(
    stage1: Stage1Result,
    entities: list[RetrievedEntity],
    low_edges: list[RetrievedLowEdge],
    high_edges: list[RetrievedHighEdge],
) -> str:
    """Format the full retrieval context for the final LLM call."""
    parts: list[str] = [f"[Theme Answer]\n{stage1.theme_answer}"]

    for e in entities:
        parts.append(f"[Entity] {e.entity} ({e.entity_type}): {e.description}")

    for le in low_edges:
        parts.append(f"[Relation] {le.entity_a} --[{le.relation}]--> {le.entity_b}")

    for he in high_edges:
        entity_str = ", ".join(he.entities)
        parts.append(f"[Association/{he.association_type}] {entity_str}: {he.association}")

    return "\n\n".join(parts)


def _deduplicate_entities(
    all_entities: list[RetrievedEntity],
    limit: int,
) -> list[RetrievedEntity]:
    seen: set[str] = set()
    unique: list[RetrievedEntity] = []
    for e in all_entities:
        if e.point_id not in seen:
            seen.add(e.point_id)
            unique.append(e)
    unique.sort(key=lambda x: x.score, reverse=True)
    return unique[:limit]


async def _align_and_search(
    keyword: str,
    theme_answer: str,
    store: QdrantStore,
) -> list[RetrievedEntity]:
    """Align one entity keyword with theme context, then search."""
    align_result = await _align_agent.run(
        f"Entity keyword: {keyword}\n\nTheme answer: {theme_answer}"
    )
    aligned_query = align_result.output.aligned_query
    return await store.search_entities(
        aligned_query, limit=settings.entity_retrieval_limit
    )


async def stage2_retrieve(
    query: str,
    stage1: Stage1Result,
    store: QdrantStore,
) -> FinalAnswer:
    """Execute stage-2 (entity-level) retrieval.

    Steps:
    1. For each entity_keyword: align with theme answer, then search entities.
    2. Deduplicate and keep top-*entity_retrieval_limit* entities.
    3. Diffuse edges (low + high order) from retrieved entity names.
    4. Assemble full context and generate the final answer.

    Args:
        query: The user's original question.
        stage1: Output from stage1_retrieve.
        store: Bootstrapped QdrantStore.

    Returns:
        FinalAnswer with synthesized answer, sources, and retrieval counts.
    """
    entity_keywords = stage1.entity_keywords or [query]

    # 1. Align + search concurrently for each entity keyword.
    search_tasks = [
        _align_and_search(kw, stage1.theme_answer, store)
        for kw in entity_keywords
    ]
    per_kw_entities = await asyncio.gather(*search_tasks)

    all_entities: list[RetrievedEntity] = []
    for batch in per_kw_entities:
        all_entities.extend(batch)

    # 2. Deduplicate.
    top_entities = _deduplicate_entities(all_entities, limit=settings.entity_retrieval_limit)

    # 3. Edge diffusion.
    entity_names = [e.entity for e in top_entities]
    low_edges, high_edges = store.diffuse_edges_from_entities(
        entity_names, limit=settings.edge_diffusion_limit
    )

    # 4. Final answer generation.
    context = _format_full_context(stage1, top_entities, low_edges, high_edges)
    final_result = await _final_agent.run(
        f"Question: {query}\n\nContext:\n{context}"
    )

    # Collect source chunk_ids.
    source_ids: set[str] = set()
    for t in stage1.retrieved_themes:
        source_ids.add(t.chunk_id)
    for e in top_entities:
        source_ids.add(e.chunk_id)
    for le in low_edges:
        source_ids.add(le.chunk_id)
    for he in high_edges:
        source_ids.add(he.chunk_id)

    return FinalAnswer(
        answer=final_result.output.answer,
        theme_answer=stage1.theme_answer,
        sources=sorted(source_ids),
        retrieved_entity_count=len(top_entities),
        retrieved_edge_count=len(low_edges) + len(high_edges),
    )
