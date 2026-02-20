"""Entity hypergraph builder for Cog-RAG.

Extracts fine-grained entities + low-order (pairwise) and high-order
(3+ entity) relations from each chunk, then upserts them to Qdrant.
"""

from __future__ import annotations

import asyncio
import logging

from pydantic_ai import Agent

from cog_rag.config import build_llm_model
from cog_rag.indexing.chunker import Chunk
from cog_rag.models import (
    EntityExtractionResult,
    EntityPayload,
    HighEdgePayload,
    HighOrderEdgeExtractionResult,
    LowEdgePayload,
    LowOrderEdgeExtractionResult,
)
from cog_rag.storage import QdrantStore

logger = logging.getLogger(__name__)

_model = build_llm_model()

_entity_agent: Agent[None, EntityExtractionResult] = Agent(
    model=_model,
    output_type=EntityExtractionResult,
    system_prompt=(
        "You are an information-extraction assistant. Extract all named entities from the text. "
        "For each entity provide: name, entity_type (person/organization/event/location/concept/other), "
        "and a brief description grounded in the text."
    ),
    retries=3,
    output_retries=3,
)

_low_edge_agent: Agent[None, LowOrderEdgeExtractionResult] = Agent(
    model=_model,
    output_type=LowOrderEdgeExtractionResult,
    system_prompt=(
        "You are a relation-extraction assistant. Given a list of entities and the source text, "
        "identify all pairwise relations between them. For each relation provide: entity_a, entity_b, "
        "relation (a short predicate), and direction (a_to_b / b_to_a / bidirectional)."
    ),
    retries=3,
    output_retries=3,
)

_high_edge_agent: Agent[None, HighOrderEdgeExtractionResult] = Agent(
    model=_model,
    output_type=HighOrderEdgeExtractionResult,
    system_prompt=(
        "You are an association-extraction assistant. Given a list of entities and the source text, "
        "identify higher-order associations involving three or more entities simultaneously. "
        "For each association provide: entities (list of 3+), association (description), "
        "association_type (co_occurrence/causal/temporal/thematic/other)."
    ),
    retries=3,
    output_retries=3,
)


async def _process_chunk(
    chunk: Chunk,
    store: QdrantStore,
    sem: asyncio.Semaphore,
) -> None:
    """Extract and upsert all entity-graph data for one chunk."""
    async with sem:
        # 1. Extract entities.
        entity_result = await _entity_agent.run(f"Text:\n\n{chunk.text}")
        entities = entity_result.output.entities

        # Upsert each entity.
        for entity in entities:
            await store.upsert_entity(
                EntityPayload(
                    entity=entity.name,
                    entity_type=entity.entity_type,
                    description=entity.description,
                    chunk_id=chunk.chunk_id,
                )
            )

        if len(entities) < 2:
            # Need at least 2 entities for any edges.
            return

        entity_names = [e.name for e in entities]
        entity_list_str = ", ".join(entity_names)

        # 2. Low-order (pairwise) edges — require >= 2 entities.
        low_result = await _low_edge_agent.run(
            f"Entities: {entity_list_str}\n\nText:\n\n{chunk.text}"
        )
        for rel in low_result.output.relations:
            await store.upsert_low_edge(
                LowEdgePayload(
                    entity_a=rel.entity_a,
                    entity_b=rel.entity_b,
                    entities=[rel.entity_a, rel.entity_b],  # for MatchAny diffusion
                    relation=rel.relation,
                    direction=rel.direction,
                    chunk_id=chunk.chunk_id,
                )
            )

        if len(entities) < 3:
            # High-order edges need at least 3 entities.
            return

        # 3. High-order edges — require >= 3 entities.
        high_result = await _high_edge_agent.run(
            f"Entities: {entity_list_str}\n\nText:\n\n{chunk.text}"
        )
        for assoc in high_result.output.associations:
            # Defensive: skip any association returned with fewer than 3 entities.
            if len(assoc.entities) < 3:
                logger.debug(
                    "Skipping high-order edge with < 3 entities in chunk %s: %s",
                    chunk.chunk_id,
                    assoc.entities,
                )
                continue
            await store.upsert_high_edge(
                HighEdgePayload(
                    entities=assoc.entities,
                    association=assoc.association,
                    association_type=assoc.association_type,
                    chunk_id=chunk.chunk_id,
                )
            )


async def build_entity_graph(
    chunks: list[Chunk],
    store: QdrantStore,
) -> None:
    """Build the entity hypergraph for all chunks.

    Args:
        chunks: List of document chunks to process.
        store: Bootstrapped QdrantStore.
    """
    sem = asyncio.Semaphore(5)
    tasks = [_process_chunk(chunk, store, sem) for chunk in chunks]
    await asyncio.gather(*tasks)
