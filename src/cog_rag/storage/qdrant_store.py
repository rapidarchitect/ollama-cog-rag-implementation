"""Qdrant-backed vector + payload store for Cog-RAG.

All five collections are managed here. Diffusion (graph traversal) is
implemented as payload-filtered scroll queries — no separate graph DB needed.
"""

from __future__ import annotations

import asyncio
import logging
import uuid

import httpx
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from cog_rag.config import (
    ALL_COLLECTIONS,
    COLLECTION_ENTITIES,
    COLLECTION_HIGH_EDGES,
    COLLECTION_KEY_ENTITIES,
    COLLECTION_LOW_EDGES,
    COLLECTION_THEMES,
    EMBED_DIM,
    settings,
)
from cog_rag.models import (
    EntityPayload,
    HighEdgePayload,
    KeyEntityPayload,
    LowEdgePayload,
    RetrievedEntity,
    RetrievedHighEdge,
    RetrievedKeyEntity,
    RetrievedLowEdge,
    RetrievedTheme,
    ThemePayload,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------


async def _embed(text: str) -> list[float]:
    """Embed a single text string via Ollama's /api/embeddings endpoint."""
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            f"{settings.ollama_base_url}/api/embeddings",
            json={"model": settings.embed_model, "prompt": text},
        )
        resp.raise_for_status()
        vector: list[float] = resp.json()["embedding"]

    if len(vector) != EMBED_DIM:
        raise RuntimeError(
            f"Embedding dimension mismatch: expected {EMBED_DIM}, got {len(vector)}. "
            f"Check that '{settings.embed_model}' is nomic-embed-text."
        )
    return vector


async def _embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed multiple texts concurrently."""
    return list(await asyncio.gather(*[_embed(t) for t in texts]))


# ---------------------------------------------------------------------------
# QdrantStore
# ---------------------------------------------------------------------------


class QdrantStore:
    """Manages all Qdrant collections and provides upsert/search/diffusion ops."""

    def __init__(self) -> None:
        if settings.qdrant_path == ":memory:":
            self._client = QdrantClient(":memory:")
        else:
            self._client = QdrantClient(path=settings.qdrant_path)

    # ------------------------------------------------------------------
    # Bootstrap
    # ------------------------------------------------------------------

    def bootstrap_collections(self) -> None:
        """Create all collections and payload indexes (idempotent)."""
        for name in ALL_COLLECTIONS:
            if not self._client.collection_exists(name):
                self._client.create_collection(
                    collection_name=name,
                    vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
                )
                logger.debug("Created collection %s", name)

        # Payload indexes for O(1) diffusion queries.
        # Wrapped in try/except — in-memory Qdrant may not support this.
        index_specs: list[tuple[str, str, PayloadSchemaType]] = [
            (COLLECTION_KEY_ENTITIES, "theme_id", PayloadSchemaType.KEYWORD),
            (COLLECTION_LOW_EDGES, "entities", PayloadSchemaType.KEYWORD),
            (COLLECTION_HIGH_EDGES, "entities", PayloadSchemaType.KEYWORD),
            (COLLECTION_THEMES, "chunk_id", PayloadSchemaType.KEYWORD),
            (COLLECTION_ENTITIES, "chunk_id", PayloadSchemaType.KEYWORD),
        ]
        for collection, field, schema in index_specs:
            try:
                self._client.create_payload_index(
                    collection_name=collection,
                    field_name=field,
                    field_schema=schema,
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "Payload index on %s.%s not created (may be unsupported in-memory): %s",
                    collection,
                    field,
                    exc,
                )

        # Smoke-test: verify MatchAny works on list payload fields.
        self._smoke_test_match_any()

    def _smoke_test_match_any(self) -> None:
        """Verify MatchAny filter works on list-typed payload fields."""
        test_id = str(uuid.uuid4())
        # Use a zero vector; we only care about payload filtering here.
        zero_vec = [0.0] * EMBED_DIM
        self._client.upsert(
            collection_name=COLLECTION_LOW_EDGES,
            wait=True,
            points=[
                PointStruct(
                    id=test_id,
                    vector=zero_vec,
                    payload={"entities": ["__smoke_a__", "__smoke_b__"], "chunk_id": "__smoke__"},
                )
            ],
        )
        results, _ = self._client.scroll(
            collection_name=COLLECTION_LOW_EDGES,
            scroll_filter=Filter(
                must=[
                    FieldCondition(key="entities", match=MatchAny(any=["__smoke_a__"]))
                ]
            ),
            limit=1,
        )
        assert len(results) >= 1, (
            "MatchAny smoke test failed — qdrant-client may not support list payload filtering. "
            "Upgrade qdrant-client or switch to a persistent store."
        )
        # Clean up smoke test point.
        self._client.delete(
            collection_name=COLLECTION_LOW_EDGES,
            points_selector=[test_id],
        )

    # ------------------------------------------------------------------
    # Upsert helpers
    # ------------------------------------------------------------------

    async def upsert_theme(self, payload: ThemePayload) -> str:
        """Upsert a theme point; returns the new point_id (UUID str)."""
        point_id = str(uuid.uuid4())
        embed_text = f"{payload.theme}. {payload.theme_summary}"
        vector = await _embed(embed_text)
        self._client.upsert(
            collection_name=COLLECTION_THEMES,
            wait=True,
            points=[PointStruct(id=point_id, vector=vector, payload=payload.model_dump())],
        )
        return point_id

    async def upsert_key_entity(self, payload: KeyEntityPayload) -> str:
        """Upsert a key-entity point; returns the new point_id."""
        point_id = str(uuid.uuid4())
        embed_text = f"{payload.entity}: {payload.description}"
        vector = await _embed(embed_text)
        self._client.upsert(
            collection_name=COLLECTION_KEY_ENTITIES,
            wait=True,
            points=[PointStruct(id=point_id, vector=vector, payload=payload.model_dump())],
        )
        return point_id

    async def upsert_entity(self, payload: EntityPayload) -> str:
        """Upsert an entity point; returns the new point_id."""
        point_id = str(uuid.uuid4())
        embed_text = f"{payload.entity} ({payload.entity_type}): {payload.description}"
        vector = await _embed(embed_text)
        self._client.upsert(
            collection_name=COLLECTION_ENTITIES,
            wait=True,
            points=[PointStruct(id=point_id, vector=vector, payload=payload.model_dump())],
        )
        return point_id

    async def upsert_low_edge(self, payload: LowEdgePayload) -> str:
        """Upsert a low-order edge point; returns the new point_id."""
        point_id = str(uuid.uuid4())
        embed_text = f"{payload.entity_a} {payload.relation} {payload.entity_b}"
        vector = await _embed(embed_text)
        self._client.upsert(
            collection_name=COLLECTION_LOW_EDGES,
            wait=True,
            points=[PointStruct(id=point_id, vector=vector, payload=payload.model_dump())],
        )
        return point_id

    async def upsert_high_edge(self, payload: HighEdgePayload) -> str:
        """Upsert a high-order edge point; returns the new point_id."""
        point_id = str(uuid.uuid4())
        embed_text = f"{payload.association_type}: {payload.association} ({', '.join(payload.entities)})"
        vector = await _embed(embed_text)
        self._client.upsert(
            collection_name=COLLECTION_HIGH_EDGES,
            wait=True,
            points=[PointStruct(id=point_id, vector=vector, payload=payload.model_dump())],
        )
        return point_id

    # ------------------------------------------------------------------
    # Vector search
    # ------------------------------------------------------------------

    async def search_themes(
        self, query_text: str, limit: int | None = None
    ) -> list[RetrievedTheme]:
        """Search COLLECTION_THEMES by semantic similarity."""
        if limit is None:
            limit = settings.theme_retrieval_limit
        vector = await _embed(query_text)
        response = self._client.query_points(
            collection_name=COLLECTION_THEMES,
            query=vector,
            limit=limit,
            with_payload=True,
        )
        results: list[RetrievedTheme] = []
        for hit in response.points:
            p = hit.payload or {}
            results.append(
                RetrievedTheme(
                    point_id=str(hit.id),
                    score=hit.score,
                    theme=p.get("theme", ""),
                    theme_summary=p.get("theme_summary", ""),
                    chunk_id=p.get("chunk_id", ""),
                    chunk_text=p.get("chunk_text", ""),
                    key_entities=p.get("key_entities", []),
                )
            )
        return results

    async def search_entities(
        self, query_text: str, limit: int | None = None
    ) -> list[RetrievedEntity]:
        """Search COLLECTION_ENTITIES by semantic similarity."""
        if limit is None:
            limit = settings.entity_retrieval_limit
        vector = await _embed(query_text)
        response = self._client.query_points(
            collection_name=COLLECTION_ENTITIES,
            query=vector,
            limit=limit,
            with_payload=True,
        )
        results: list[RetrievedEntity] = []
        for hit in response.points:
            p = hit.payload or {}
            results.append(
                RetrievedEntity(
                    point_id=str(hit.id),
                    score=hit.score,
                    entity=p.get("entity", ""),
                    entity_type=p.get("entity_type", "other"),
                    description=p.get("description", ""),
                    chunk_id=p.get("chunk_id", ""),
                )
            )
        return results

    # ------------------------------------------------------------------
    # Payload diffusion (graph neighbourhood expansion)
    # ------------------------------------------------------------------

    def diffuse_key_entities_from_theme(
        self, theme_point_id: str, limit: int = 20
    ) -> list[RetrievedKeyEntity]:
        """Return all key entities linked to a theme point via theme_id."""
        results_raw, _ = self._client.scroll(
            collection_name=COLLECTION_KEY_ENTITIES,
            scroll_filter=Filter(
                must=[FieldCondition(key="theme_id", match=MatchValue(value=theme_point_id))]
            ),
            limit=limit,
            with_payload=True,
        )
        out: list[RetrievedKeyEntity] = []
        for r in results_raw:
            p = r.payload or {}
            out.append(
                RetrievedKeyEntity(
                    point_id=str(r.id),
                    entity=p.get("entity", ""),
                    description=p.get("description", ""),
                    importance=p.get("importance", 0.0),
                    chunk_id=p.get("chunk_id", ""),
                    theme_id=p.get("theme_id", ""),
                )
            )
        return out

    def diffuse_edges_from_entities(
        self,
        entity_names: list[str],
        limit: int | None = None,
    ) -> tuple[list[RetrievedLowEdge], list[RetrievedHighEdge]]:
        """Return all edges (low and high order) touching any of the given entities."""
        if limit is None:
            limit = settings.edge_diffusion_limit
        if not entity_names:
            return [], []

        filt = Filter(
            must=[FieldCondition(key="entities", match=MatchAny(any=entity_names))]
        )

        low_raw, _ = self._client.scroll(
            collection_name=COLLECTION_LOW_EDGES,
            scroll_filter=filt,
            limit=limit,
            with_payload=True,
        )
        high_raw, _ = self._client.scroll(
            collection_name=COLLECTION_HIGH_EDGES,
            scroll_filter=filt,
            limit=limit,
            with_payload=True,
        )

        low_edges: list[RetrievedLowEdge] = []
        for r in low_raw:
            p = r.payload or {}
            low_edges.append(
                RetrievedLowEdge(
                    point_id=str(r.id),
                    entity_a=p.get("entity_a", ""),
                    entity_b=p.get("entity_b", ""),
                    relation=p.get("relation", ""),
                    chunk_id=p.get("chunk_id", ""),
                )
            )

        high_edges: list[RetrievedHighEdge] = []
        for r in high_raw:
            p = r.payload or {}
            high_edges.append(
                RetrievedHighEdge(
                    point_id=str(r.id),
                    entities=p.get("entities", []),
                    association=p.get("association", ""),
                    association_type=p.get("association_type", "other"),
                    chunk_id=p.get("chunk_id", ""),
                )
            )

        return low_edges, high_edges

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[str]:
        """Return deduplicated chunk texts for the given chunk_ids."""
        if not chunk_ids:
            return []
        results_raw, _ = self._client.scroll(
            collection_name=COLLECTION_THEMES,
            scroll_filter=Filter(
                must=[FieldCondition(key="chunk_id", match=MatchAny(any=chunk_ids))]
            ),
            limit=len(chunk_ids) * 3,  # themes may repeat chunk_ids
            with_payload=True,
        )
        seen: set[str] = set()
        texts: list[str] = []
        for r in results_raw:
            p = r.payload or {}
            text = p.get("chunk_text", "")
            if text and text not in seen:
                seen.add(text)
                texts.append(text)
        return texts

    # ------------------------------------------------------------------
    # Test utilities
    # ------------------------------------------------------------------

    def delete_all_collections(self) -> None:
        """Delete every Cog-RAG collection. For test teardown only."""
        for name in ALL_COLLECTIONS:
            if self._client.collection_exists(name):
                self._client.delete_collection(name)
