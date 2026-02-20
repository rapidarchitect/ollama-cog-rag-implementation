# Cog-RAG

A Python implementation of the **Cog-Inspired Dual-Hypergraph with Theme Alignment Retrieval-Augmented Generation** architecture.

> **Paper:** Zhang et al., "Cog-Inspired Dual-Hypergraph with Theme Alignment Retrieval-Augmented Generation," AAAI 2026 (arXiv:2511.13201v1)
> [https://arxiv.org/abs/2511.13201](https://arxiv.org/abs/2511.13201)

---

## What is Cog-RAG?

Standard RAG retrieves flat, semantically similar chunks. Cog-RAG mirrors the top-down structure of human cognition: first form a global understanding of what a document is _about_, then drill into fine-grained factual details.

It does this with two hypergraphs built at index time:

| Hypergraph                       | What it captures                                                                  | How it's queried                                                                 |
| -------------------------------- | --------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| **Theme hypergraph** (𝒢_theme)   | Dominant narrative theme per chunk + key entities central to that theme           | Vector search on theme embeddings → payload diffusion to key entities            |
| **Entity hypergraph** (𝒢_entity) | All named entities + pairwise (low-order) and multi-entity (high-order) relations | Theme-aligned vector search on entity embeddings → `MatchAny` diffusion to edges |

At query time retrieval runs in two stages:

```
Query ──► Stage 1: Theme retrieval
          keyword extraction → theme vector search → key-entity diffusion → theme answer
                    │
                    ▼
          Stage 2: Entity retrieval (theme-aligned)
          aligned keyword search → entity vector search → edge diffusion → final answer
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    CogRAGPipeline                        │
│                                                          │
│  index_document()                query()                 │
│       │                              │                   │
│       ├── chunk_document()           ├── stage1_retrieve()
│       │                              │     keyword extraction
│       ├── build_theme_graph()        │     theme vector search
│       │   per chunk:                 │     key-entity diffusion
│       │   • extract theme            │     theme answer (LLM)
│       │   • extract key entities     │                   │
│       │   • upsert to Qdrant         └── stage2_retrieve()
│       │                                    align entity kws
│       └── build_entity_graph()            entity search
│           per chunk:                       edge diffusion
│           • extract entities              final answer (LLM)
│           • extract low-order edges
│           • extract high-order edges
│           • upsert to Qdrant
│
└─────────────────────────────────────────────────────────┘

Storage: QdrantStore (5 collections, in-memory or on-disk)
LLM:     pydantic-ai agents → OpenAI-compatible endpoint (Ollama)
Embed:   httpx → Ollama /api/embeddings (768-dim)
```

### Five Qdrant Collections

| Collection         | Contents                           | Diffusion key              |
| ------------------ | ---------------------------------- | -------------------------- |
| `cog_themes`       | Theme + summary + chunk text       | `chunk_id` (MatchAny)      |
| `cog_key_entities` | Key entities linked to their theme | `theme_id` (MatchValue)    |
| `cog_entities`     | All fine-grained entities          | `chunk_id` (MatchAny)      |
| `cog_low_edges`    | Pairwise entity relations          | `entities` list (MatchAny) |
| `cog_high_edges`   | 3+-entity associations             | `entities` list (MatchAny) |

Graph traversal ("diffusion") is implemented as Qdrant payload-filter scroll queries — no separate graph database required.

---

## Requirements

- Python 3.12+
- [Ollama](https://ollama.com/) running locally (default: `http://localhost:11434`)
- An embedding model and a chat model pulled in Ollama

```bash
# Tested with:
ollama pull nomic-embed-text   # 768-dim — default embed model
# or
ollama pull embeddinggemma:latest  # also 768-dim, works as drop-in

ollama pull kimi-k2.5:cloud    # default LLM (cloud-routed)
# or any OpenAI-compatible model served by Ollama
```

---

## Installation

```bash
git clone <repo>
cd cog-rag
uv sync --extra dev
```

---

## Configuration

Settings are loaded from environment variables (prefix `COG_RAG_`) or a `.env` file in the project root.

| Variable                         | Default                  | Description                                   |
| -------------------------------- | ------------------------ | --------------------------------------------- |
| `COG_RAG_OLLAMA_BASE_URL`        | `http://localhost:11434` | Ollama base URL                               |
| `COG_RAG_LLM_MODEL`              | `kimi-k2.5:cloud`        | Chat model name                               |
| `COG_RAG_EMBED_MODEL`            | `nomic-embed-text`       | Embedding model name (must be 768-dim)        |
| `COG_RAG_QDRANT_PATH`            | `:memory:`               | Qdrant storage path (`:memory:` or file path) |
| `COG_RAG_CHUNK_SIZE`             | `512`                    | Characters per chunk                          |
| `COG_RAG_CHUNK_OVERLAP`          | `64`                     | Overlap between consecutive chunks            |
| `COG_RAG_THEME_RETRIEVAL_LIMIT`  | `5`                      | Max themes returned per keyword in Stage 1    |
| `COG_RAG_ENTITY_RETRIEVAL_LIMIT` | `10`                     | Max entities returned per keyword in Stage 2  |
| `COG_RAG_EDGE_DIFFUSION_LIMIT`   | `15`                     | Max edges returned per diffusion query        |

Example `.env`:

```env
COG_RAG_EMBED_MODEL=embeddinggemma:latest
COG_RAG_LLM_MODEL=kimi-k2.5:cloud
COG_RAG_QDRANT_PATH=./data/qdrant
```

> **Embedding dimension:** The system hard-asserts 768-dim at embed time. If you switch models, ensure the new model also produces 768-dim vectors, or update `EMBED_DIM` in `config.py` and recreate all collections.

---

## Usage

### Programmatic API

```python
import asyncio
from cog_rag import CogRAGPipeline

async def main():
    pipeline = CogRAGPipeline()
    pipeline.bootstrap()                 # creates Qdrant collections (idempotent)

    # Index a document
    stats = await pipeline.index_document(
        text="Marie Curie was a Polish-born physicist...",
        doc_id="curie_bio",
    )
    print(stats)  # {'chunk_count': 3, 'doc_id': 'curie_bio'}

    # Query
    answer = await pipeline.query("Who discovered radium?")
    print(answer.answer)
    print(answer.theme_answer)
    print(answer.sources)              # list of source chunk_ids
    print(answer.retrieved_entity_count)
    print(answer.retrieved_edge_count)

asyncio.run(main())
```

### Demo script

```bash
uv run python examples/demo.py
```

Indexes a short document about the Treaty of Westphalia, then runs a query about its negotiators.

### Indexing a PDF

```bash
uv run python examples/e2e_aws_ebook.py
```

Extracts the first 30 pages of an AWS ebook PDF, indexes them, and runs three topical queries. Edit `PDF_PATH`, `PAGES_TO_INDEX`, and `QUERIES` at the top of the file to use your own document.

---

## Running Tests

```bash
# Full unit suite (no live Ollama required — agents + embeddings are mocked)
uv run pytest tests/ -v

# Team A gate: foundation
uv run pytest tests/test_config.py tests/test_models.py tests/test_qdrant_store.py -v

# Team B gate: indexing
uv run pytest tests/test_chunker.py tests/test_theme_graph.py tests/test_entity_graph.py -v

# Team C gate: retrieval
uv run pytest tests/test_stage1.py tests/test_stage2.py tests/test_pipeline.py -v
```

All 72 tests run offline (LLM agents and embedding endpoint are patched with `unittest.mock`).

---

## Project Structure

```
cog-rag/
├── pyproject.toml
├── .env                          # local config overrides (not committed)
├── src/
│   └── cog_rag/
│       ├── __init__.py           # re-exports CogRAGPipeline, FinalAnswer
│       ├── config.py             # Settings, collection constants, build_llm_model()
│       ├── models.py             # Pydantic models: extraction, payload, retrieval, output
│       ├── pipeline.py           # CogRAGPipeline: index_document() + query()
│       ├── indexing/
│       │   ├── chunker.py        # Sliding-window character chunker
│       │   ├── theme_graph.py    # Theme + key-entity LLM extraction → Qdrant
│       │   └── entity_graph.py   # Entity + low/high-edge extraction → Qdrant
│       ├── storage/
│       │   └── qdrant_store.py   # All 5 collections; MatchAny diffusion
│       └── retrieval/
│           ├── stage1_theme.py   # Keyword → theme search → key-entity diffusion
│           └── stage2_entity.py  # Theme-aligned entity search → edge diffusion
├── tests/
│   ├── conftest.py               # store, pipeline, sample_text fixtures
│   ├── test_config.py
│   ├── test_models.py
│   ├── test_chunker.py
│   ├── test_theme_graph.py
│   ├── test_entity_graph.py
│   ├── test_qdrant_store.py
│   ├── test_stage1.py
│   ├── test_stage2.py
│   └── test_pipeline.py
└── examples/
    ├── demo.py                   # Treaty of Westphalia end-to-end demo
    └── e2e_aws_ebook.py          # PDF indexing + query demo
```

---

## Design Decisions

| Decision                                     | Rationale                                                                                                                                      |
| -------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| Qdrant payload filtering for graph diffusion | No graph DB needed. `MatchAny` on indexed `entities` field gives one-hop neighbourhood expansion.                                              |
| `asyncio.Semaphore(5)` in graph builders     | Prevents overwhelming local Ollama. `kimi-k2.5:cloud` is cloud-routed; >5 concurrent calls cause timeouts.                                     |
| Explicit `OpenAIChatModel + OpenAIProvider`  | `kimi-k2.5:cloud` contains a colon which breaks pydantic-ai's short-string model-name parser.                                                  |
| `httpx` directly for embeddings              | Ollama's `/api/embeddings` endpoint is not covered by pydantic-ai's model interface.                                                           |
| 768-dim hard assertion at embed time         | nomic-embed-text and embeddinggemma are both 768-dim. Hard assertion catches silent dimension mismatches before they corrupt the vector store. |
| `output_retries=3` on all agents             | kimi-k2.5 occasionally returns malformed JSON for structured output; pydantic-ai retries silently.                                             |

---

## Known Limitations

- **In-memory Qdrant:** The default `:memory:` store is lost when the process exits. Set `COG_RAG_QDRANT_PATH=./data/qdrant` for persistence.
- **Payload indexes:** Qdrant in-memory mode does not support payload indexes (a warning is logged). Scroll queries still work; they just perform a full scan. Use a persistent store for large corpora.
- **Embedding model must be 768-dim.** The dimension is a hard constant. If you use a different model, update `EMBED_DIM` in `config.py` and recreate collections.
- **Indexing throughput:** Each chunk requires 2 LLM calls (theme + entity graph) concurrently, capped at 5 concurrent chunks. Large documents take significant time with a cloud-routed LLM.
- **No cross-document deduplication:** Entities and edges are indexed per-chunk. The same entity name from different chunks produces separate points.

---

## Paper Reference

```bibtex
@inproceedings{zhang2025cograg,
  title     = {Cog-Inspired Dual-Hypergraph with Theme Alignment
               Retrieval-Augmented Generation},
  author    = {Zhang et al.},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2026},
  note      = {arXiv preprint arXiv:2511.13201v1},
  url       = {https://arxiv.org/abs/2511.13201}
}
```
