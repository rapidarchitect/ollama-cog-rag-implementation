"""Shared pytest fixtures for Cog-RAG tests."""

from __future__ import annotations

import pytest
import pytest_asyncio

from cog_rag.pipeline import CogRAGPipeline
from cog_rag.storage import QdrantStore


@pytest.fixture(scope="function")
def store() -> QdrantStore:
    """Fresh in-memory QdrantStore, fully bootstrapped."""
    s = QdrantStore()
    s.bootstrap_collections()
    return s


@pytest_asyncio.fixture(scope="function")
async def pipeline() -> CogRAGPipeline:
    """Bootstrapped CogRAGPipeline backed by in-memory Qdrant."""
    p = CogRAGPipeline()
    p.bootstrap()
    return p


@pytest.fixture(scope="session")
def sample_text() -> str:
    """~6 sentences about Marie Curie, reused across unit tests."""
    return (
        "Marie Curie was a Polish-born physicist and chemist who conducted pioneering research "
        "on radioactivity. She was the first woman to win a Nobel Prize, and the only person to "
        "win the Nobel Prize in two different sciences — Physics in 1903 and Chemistry in 1911. "
        "Together with her husband Pierre Curie, she discovered the elements polonium and radium. "
        "Curie developed mobile X-ray units, known as petites Curies, during World War I to assist "
        "battlefield surgeons. She founded the Curie Institutes in Paris and Warsaw, which remain "
        "major centres of medical research. Her work laid the foundation for modern nuclear physics "
        "and opened the door for women in science."
    )
