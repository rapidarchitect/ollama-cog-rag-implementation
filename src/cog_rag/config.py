"""Configuration module for Cog-RAG.

Provides settings loaded from environment variables with COG_RAG_ prefix,
collection name constants, and a factory for the LLM model.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict

# Embedding dimension for nomic-embed-text
EMBED_DIM: int = 768

# Qdrant collection names
COLLECTION_THEMES = "cog_themes"
COLLECTION_KEY_ENTITIES = "cog_key_entities"
COLLECTION_ENTITIES = "cog_entities"
COLLECTION_LOW_EDGES = "cog_low_edges"
COLLECTION_HIGH_EDGES = "cog_high_edges"

ALL_COLLECTIONS: list[str] = [
    COLLECTION_THEMES,
    COLLECTION_KEY_ENTITIES,
    COLLECTION_ENTITIES,
    COLLECTION_LOW_EDGES,
    COLLECTION_HIGH_EDGES,
]


class Settings(BaseSettings):
    """Application settings loaded from environment with COG_RAG_ prefix."""

    model_config = SettingsConfigDict(
        env_prefix="COG_RAG_",
        extra="ignore",
        env_file=".env",
        env_file_encoding="utf-8",
    )

    ollama_base_url: str = "http://localhost:11434"
    llm_model: str = "kimi-k2.5:cloud"
    embed_model: str = "nomic-embed-text"
    qdrant_path: str = ":memory:"

    chunk_size: int = 512
    chunk_overlap: int = 64

    theme_retrieval_limit: int = 5
    entity_retrieval_limit: int = 10
    edge_diffusion_limit: int = 15


settings = Settings()


def build_llm_model():
    """Build an OpenAIChatModel pointed at the local Ollama instance.

    Uses explicit constructor form to avoid the colon in 'kimi-k2.5:cloud'
    being misparsed by the short-string model identifier parser.
    """
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    provider = OpenAIProvider(
        base_url=f"{settings.ollama_base_url}/v1",
        api_key="ollama",  # Ollama doesn't require a real key
    )
    return OpenAIChatModel(model_name=settings.llm_model, provider=provider)
