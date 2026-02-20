"""Top-level CogRAGPipeline: index documents, then query them.

Orchestrates the two graph builders (theme + entity) during indexing and
the two retrieval stages during querying.
"""

from __future__ import annotations

import asyncio
import logging

from cog_rag.indexing import build_entity_graph, build_theme_graph, chunk_document
from cog_rag.models import FinalAnswer
from cog_rag.retrieval.stage1_theme import stage1_retrieve
from cog_rag.retrieval.stage2_entity import stage2_retrieve
from cog_rag.storage import QdrantStore

logger = logging.getLogger(__name__)


class CogRAGPipeline:
    """Entry point for the Cog-RAG system.

    Usage::

        pipeline = CogRAGPipeline()
        pipeline.bootstrap()                        # idempotent
        await pipeline.index_document(text, doc_id)
        answer = await pipeline.query("Who discovered radium?")
    """

    def __init__(self) -> None:
        self._store = QdrantStore()

    def bootstrap(self) -> None:
        """Create Qdrant collections and indexes (idempotent)."""
        self._store.bootstrap_collections()

    async def index_document(
        self,
        text: str,
        doc_id: str,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> dict[str, object]:
        """Chunk *text* and build both hypergraphs concurrently.

        Args:
            text: Raw document text to index.
            doc_id: Stable identifier for this document.
            chunk_size: Override default chunk size.
            chunk_overlap: Override default overlap.

        Returns:
            Dict with ``chunk_count`` and ``doc_id``.

        Raises:
            ValueError: If *text* is empty or whitespace-only.
        """
        if not text or not text.strip():
            raise ValueError("text must not be empty")

        chunks = chunk_document(text, doc_id, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        await asyncio.gather(
            build_theme_graph(chunks, self._store),
            build_entity_graph(chunks, self._store),
        )

        logger.info("Indexed %d chunks for doc_id=%s", len(chunks), doc_id)
        return {"chunk_count": len(chunks), "doc_id": doc_id}

    async def query(self, question: str) -> FinalAnswer:
        """Answer *question* using two-stage cognitive retrieval.

        Args:
            question: Natural-language question.

        Returns:
            FinalAnswer with synthesized answer and retrieval metadata.

        Raises:
            ValueError: If *question* is empty or whitespace-only.
        """
        if not question or not question.strip():
            raise ValueError("question must not be empty")

        stage1 = await stage1_retrieve(question, self._store)
        return await stage2_retrieve(question, stage1, self._store)

    def reset(self) -> None:
        """Destroy and recreate all collections. For tests only."""
        self._store.delete_all_collections()
        self._store.bootstrap_collections()
