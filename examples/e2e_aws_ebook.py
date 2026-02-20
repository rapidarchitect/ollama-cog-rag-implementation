"""End-to-end test with the AWS Marketplace Cloud-Native eBook.

Indexes the first 30 pages of the PDF, then runs three topical queries.
Uses chunk_size=2048 / chunk_overlap=128 to limit LLM call count.

Usage:
    uv run python examples/e2e_aws_ebook.py
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from pathlib import Path

import pypdf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
)
logger = logging.getLogger("e2e_aws")

PDF_PATH = Path("/Users/mikeh/Downloads/AWS_Marketplace_Cloud-Native_eBook_Compilation_FINAL New links.pdf")
PAGES_TO_INDEX = 30          # first N pages
CHUNK_SIZE     = 2048        # chars per chunk (larger → fewer LLM calls)
CHUNK_OVERLAP  = 128         # overlap chars
DOC_ID         = "aws_cloud_native_ebook"

QUERIES = [
    "What are the key principles of cloud-native DevOps on AWS?",
    "How does AWS recommend implementing CI/CD pipelines?",
    "What tools and services does AWS recommend for container orchestration?",
]


def extract_pdf_text(path: Path, n_pages: int) -> str:
    """Extract plain text from the first *n_pages* of a PDF."""
    reader = pypdf.PdfReader(str(path))
    total = len(reader.pages)
    pages = min(n_pages, total)
    logger.info("PDF has %d pages; extracting first %d", total, pages)
    parts: list[str] = []
    for i in range(pages):
        text = reader.pages[i].extract_text() or ""
        if text.strip():
            parts.append(text.strip())
    return "\n\n".join(parts)


async def main() -> None:
    from cog_rag import CogRAGPipeline

    if not PDF_PATH.exists():
        logger.error("PDF not found: %s", PDF_PATH)
        sys.exit(1)

    # ------------------------------------------------------------------ #
    # 1. Extract text
    # ------------------------------------------------------------------ #
    t0 = time.perf_counter()
    doc_text = extract_pdf_text(PDF_PATH, PAGES_TO_INDEX)
    char_count = len(doc_text)
    logger.info("Extracted %d chars from first %d pages", char_count, PAGES_TO_INDEX)

    # ------------------------------------------------------------------ #
    # 2. Bootstrap pipeline
    # ------------------------------------------------------------------ #
    pipeline = CogRAGPipeline()
    pipeline.bootstrap()
    logger.info("Pipeline bootstrapped")

    # ------------------------------------------------------------------ #
    # 3. Index
    # ------------------------------------------------------------------ #
    logger.info("Starting indexing (chunk_size=%d, overlap=%d)…", CHUNK_SIZE, CHUNK_OVERLAP)
    t_index = time.perf_counter()
    stats = await pipeline.index_document(
        doc_text,
        doc_id=DOC_ID,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    elapsed_index = time.perf_counter() - t_index
    logger.info(
        "Indexed %d chunks for '%s' in %.1fs",
        stats["chunk_count"], stats["doc_id"], elapsed_index,
    )

    # ------------------------------------------------------------------ #
    # 4. Query
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 70)
    print(f"INDEXED: {stats['chunk_count']} chunks | {char_count} chars | {elapsed_index:.1f}s")
    print("=" * 70)

    for i, query in enumerate(QUERIES, 1):
        print(f"\n{'─' * 70}")
        print(f"[Query {i}] {query}")
        print("─" * 70)
        t_q = time.perf_counter()
        answer = await pipeline.query(query)
        elapsed_q = time.perf_counter() - t_q

        print(f"\nStage 1 — Theme Answer ({elapsed_q:.1f}s):")
        print(f"  {answer.theme_answer}")
        print(f"\nStage 2 — Final Answer:")
        # Wrap long lines at 70 chars for readability
        words = answer.answer.split()
        line, lines = [], []
        for w in words:
            if sum(len(x) + 1 for x in line) + len(w) > 68:
                lines.append("  " + " ".join(line))
                line = [w]
            else:
                line.append(w)
        if line:
            lines.append("  " + " ".join(line))
        print("\n".join(lines))

        print(f"\n  Sources: {answer.sources[:5]}{'…' if len(answer.sources) > 5 else ''}")
        print(f"  Entities: {answer.retrieved_entity_count} | Edges: {answer.retrieved_edge_count}")

    total_elapsed = time.perf_counter() - t0
    print(f"\n{'=' * 70}")
    print(f"Total wall time: {total_elapsed:.1f}s")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())
