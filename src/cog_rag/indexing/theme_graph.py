"""Theme hypergraph builder for Cog-RAG.

Extracts one theme + its key entities per chunk using LLM agents,
then upserts them into the theme and key-entity Qdrant collections.
"""

from __future__ import annotations

import asyncio
import logging

from pydantic_ai import Agent

from cog_rag.config import build_llm_model
from cog_rag.indexing.chunker import Chunk
from cog_rag.models import (
    KeyEntityExtractionResult,
    KeyEntityPayload,
    ThemeExtractionResult,
    ThemePayload,
)
from cog_rag.storage import QdrantStore

logger = logging.getLogger(__name__)

# Module-level agent singletons (one model instance shared across agents).
_model = build_llm_model()

_theme_agent: Agent[None, ThemeExtractionResult] = Agent(
    model=_model,
    output_type=ThemeExtractionResult,
    system_prompt=(
        "You are a text-analysis assistant. Given a text chunk, identify the single dominant "
        "narrative theme — the overarching topic or story that the passage is primarily about. "
        "Return a short theme label and a 1-2 sentence summary."
    ),
    retries=3,
    output_retries=3,
)

_key_entity_agent: Agent[None, KeyEntityExtractionResult] = Agent(
    model=_model,
    output_type=KeyEntityExtractionResult,
    system_prompt=(
        "You are a text-analysis assistant. Given a theme and a text chunk, extract the key "
        "entities that are central to that theme. Score each entity's importance on a 0–1 scale "
        "relative to the theme. Include only entities that are essential to understanding the theme."
    ),
    retries=3,
    output_retries=3,
)


async def _process_chunk(
    chunk: Chunk,
    store: QdrantStore,
    sem: asyncio.Semaphore,
) -> tuple[str, str]:
    """Process one chunk: extract theme + key entities, upsert to store.

    Returns (chunk_id, theme_point_id).
    """
    async with sem:
        # 1. Extract theme.
        theme_result = await _theme_agent.run(f"Text chunk:\n\n{chunk.text}")
        t = theme_result.output

        # 2. Extract key entities relative to the theme.
        ke_result = await _key_entity_agent.run(
            f"Theme: {t.theme}\n\nText chunk:\n\n{chunk.text}"
        )

        # 3. Upsert theme point.
        key_entity_names = [e.name for e in ke_result.output.entities]
        theme_point_id = await store.upsert_theme(
            ThemePayload(
                theme=t.theme,
                theme_summary=t.theme_summary,
                chunk_id=chunk.chunk_id,
                chunk_text=chunk.text,
                key_entities=key_entity_names,
            )
        )

        # 4. Upsert key entity points.
        for entity in ke_result.output.entities:
            await store.upsert_key_entity(
                KeyEntityPayload(
                    entity=entity.name,
                    description=entity.description,
                    importance=entity.importance,
                    theme_id=theme_point_id,
                    chunk_id=chunk.chunk_id,
                )
            )

    logger.debug("Chunk %s → theme_point %s", chunk.chunk_id, theme_point_id)
    return chunk.chunk_id, theme_point_id


async def build_theme_graph(
    chunks: list[Chunk],
    store: QdrantStore,
) -> dict[str, str]:
    """Build the theme hypergraph for all chunks.

    Args:
        chunks: List of document chunks to process.
        store: Bootstrapped QdrantStore.

    Returns:
        Mapping of chunk_id → theme_point_id.
    """
    sem = asyncio.Semaphore(5)
    tasks = [_process_chunk(chunk, store, sem) for chunk in chunks]
    pairs = await asyncio.gather(*tasks)
    return dict(pairs)
