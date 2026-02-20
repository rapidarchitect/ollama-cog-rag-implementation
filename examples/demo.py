"""End-to-end Cog-RAG demo.

Prerequisites:
    ollama pull nomic-embed-text
    ollama pull kimi-k2.5:cloud   # or set COG_RAG_LLM_MODEL in .env

Usage:
    uv run python examples/demo.py
"""

from __future__ import annotations

import asyncio
import logging

logging.basicConfig(level=logging.INFO)

DOCUMENT = """
The Peace of Westphalia of 1648 ended the Thirty Years' War in the Holy Roman Empire
and the Eighty Years' War between Spain and the Dutch Republic. The negotiations were
conducted in two Westphalian cities: Osnabrück and Münster. Key negotiators included
Count Maximilian von Trauttmansdorff representing the Habsburg Emperor Ferdinand III,
and Cardinal Jules Mazarin acting for the French Crown under Louis XIV.
The Dutch Republic sent Adriaan Pauw and Johan de Knuyt as its representatives.
The Swedish delegation was led by Johan Oxenstierna and Johan Adler Salvius.
The treaties established the principle of state sovereignty — each ruler would determine
the religion of their own territory — and created a new international order based on
the co-existence of sovereign states, widely considered the foundation of modern
international law and diplomacy.
"""

QUERY = "Who were the main negotiators at the Peace of Westphalia?"


async def main() -> None:
    from cog_rag import CogRAGPipeline

    pipeline = CogRAGPipeline()
    pipeline.bootstrap()
    print("Bootstrap complete.\n")

    print("Indexing document about the Peace of Westphalia...")
    stats = await pipeline.index_document(DOCUMENT.strip(), doc_id="westphalia_1648")
    print(f"  Indexed {stats['chunk_count']} chunk(s) for doc '{stats['doc_id']}'.\n")

    print(f"Query: {QUERY}\n")
    answer = await pipeline.query(QUERY)

    print("=" * 60)
    print("Stage 1 — Theme Answer:")
    print(f"  {answer.theme_answer}\n")

    print("Stage 2 — Final Answer:")
    print(f"  {answer.answer}\n")

    print(f"Sources (chunk_ids): {answer.sources}")
    print(f"Entities retrieved:  {answer.retrieved_entity_count}")
    print(f"Edges retrieved:     {answer.retrieved_edge_count}")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
