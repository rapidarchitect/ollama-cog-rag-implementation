"""Stage 1 retrieval — theme-level top-down search.

Mirrors the top-down cognitive step: keyword extraction → theme vector search
→ key-entity diffusion → theme-grounded partial answer.
"""

from __future__ import annotations

import asyncio
import logging

from pydantic import BaseModel
from pydantic_ai import Agent

from cog_rag.config import build_llm_model, settings
from cog_rag.models import (
    QueryKeywordExtractionResult,
    RetrievedKeyEntity,
    RetrievedTheme,
    Stage1Result,
)
from cog_rag.storage import QdrantStore

logger = logging.getLogger(__name__)

_model = build_llm_model()


class _ThemeAnswerOutput(BaseModel):
    answer: str
    confidence: float


_keyword_agent: Agent[None, QueryKeywordExtractionResult] = Agent(
    model=_model,
    output_type=QueryKeywordExtractionResult,
    system_prompt=(
        "You are a query-analysis assistant. Split the user's question into two keyword lists: "
        "theme_keywords (broad narrative/topic keywords for semantic theme search) and "
        "entity_keywords (specific named entities, people, places, concepts). "
        "Each list should have 1-4 concise keywords."
    ),
    retries=3,
    output_retries=3,
)

_theme_answer_agent: Agent[None, _ThemeAnswerOutput] = Agent(
    model=_model,
    output_type=_ThemeAnswerOutput,
    system_prompt=(
        "You are a question-answering assistant. Given a question and context retrieved from a "
        "knowledge base (themes and key entities), provide a high-level thematic answer. "
        "Be concise and ground your answer in the provided context."
    ),
    retries=3,
    output_retries=3,
)


def _format_theme_context(
    themes: list[RetrievedTheme],
    key_entities: list[RetrievedKeyEntity],
) -> str:
    """Format retrieved themes and key entities into an LLM context string."""
    parts: list[str] = []
    for t in themes:
        parts.append(
            f"[Theme] {t.theme}\n"
            f"{t.theme_summary}\n"
            f"[Chunk] {t.chunk_text[:500]}"
        )
    for ke in key_entities:
        parts.append(
            f"[Key Entity] {ke.entity} (importance={ke.importance:.2f}): {ke.description}"
        )
    return "\n\n".join(parts)


def _deduplicate_themes(
    all_themes: list[RetrievedTheme],
    limit: int,
) -> list[RetrievedTheme]:
    """Deduplicate by point_id and return top-*limit* by score."""
    seen: set[str] = set()
    unique: list[RetrievedTheme] = []
    for t in all_themes:
        if t.point_id not in seen:
            seen.add(t.point_id)
            unique.append(t)
    unique.sort(key=lambda x: x.score, reverse=True)
    return unique[:limit]


def _deduplicate_key_entities(
    all_ke: list[RetrievedKeyEntity],
) -> list[RetrievedKeyEntity]:
    seen: set[str] = set()
    unique: list[RetrievedKeyEntity] = []
    for ke in all_ke:
        if ke.point_id not in seen:
            seen.add(ke.point_id)
            unique.append(ke)
    return unique


async def stage1_retrieve(query: str, store: QdrantStore) -> Stage1Result:
    """Execute stage-1 (theme-level) retrieval.

    Steps:
    1. Extract theme_keywords + entity_keywords from the query.
    2. Fan-out: search themes for each theme_keyword concurrently.
    3. Deduplicate and keep top-*theme_retrieval_limit* themes by score.
    4. Diffuse: expand each theme to its key entities.
    5. Build context and generate a theme-grounded partial answer.

    Args:
        query: The user's question.
        store: Bootstrapped QdrantStore.

    Returns:
        Stage1Result with theme answer, retrieved themes, and diffused key entities.
    """
    # 1. Extract keywords.
    kw_result = await _keyword_agent.run(query)
    kws = kw_result.output
    theme_keywords = kws.theme_keywords or [query]
    entity_keywords = kws.entity_keywords

    # 2. Fan-out theme searches.
    search_coros = [
        store.search_themes(kw, limit=settings.theme_retrieval_limit)
        for kw in theme_keywords
    ]
    per_kw_themes = await asyncio.gather(*search_coros)

    all_themes: list[RetrievedTheme] = []
    for batch in per_kw_themes:
        all_themes.extend(batch)

    # 3. Deduplicate.
    top_themes = _deduplicate_themes(all_themes, limit=settings.theme_retrieval_limit)

    # 4. Diffuse key entities from each top theme.
    all_key_entities: list[RetrievedKeyEntity] = []
    for theme in top_themes:
        entities = store.diffuse_key_entities_from_theme(theme.point_id)
        all_key_entities.extend(entities)
    all_key_entities = _deduplicate_key_entities(all_key_entities)

    # 5. Format context and generate theme answer.
    context = _format_theme_context(top_themes, all_key_entities)
    answer_result = await _theme_answer_agent.run(
        f"Question: {query}\n\nContext:\n{context}"
    )

    return Stage1Result(
        theme_answer=answer_result.output.answer,
        retrieved_themes=top_themes,
        diffused_key_entities=all_key_entities,
        theme_keywords=theme_keywords,
        entity_keywords=entity_keywords,
    )
