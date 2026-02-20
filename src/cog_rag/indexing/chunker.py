"""Text chunker for Cog-RAG.

Splits a document into overlapping fixed-size character windows.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Chunk:
    """An immutable text chunk produced by chunk_document."""

    chunk_id: str  # UUID4 string
    text: str
    char_start: int
    char_end: int
    doc_id: str


def chunk_document(
    text: str,
    doc_id: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Chunk]:
    """Split *text* into overlapping character windows.

    Args:
        text: Raw document text.
        doc_id: Identifier for the source document.
        chunk_size: Window size in characters. Defaults to settings.chunk_size.
        chunk_overlap: Overlap between consecutive windows in characters.
            Defaults to settings.chunk_overlap.

    Returns:
        List of Chunk objects (empty list for blank input).

    Raises:
        ValueError: If chunk_overlap >= chunk_size.
    """
    from cog_rag.config import settings

    if chunk_size is None:
        chunk_size = settings.chunk_size
    if chunk_overlap is None:
        chunk_overlap = settings.chunk_overlap

    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be less than chunk_size ({chunk_size})"
        )

    if not text or not text.strip():
        return []

    step = chunk_size - chunk_overlap
    chunks: list[Chunk] = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + chunk_size, n)
        chunks.append(
            Chunk(
                chunk_id=str(uuid.uuid4()),
                text=text[start:end],
                char_start=start,
                char_end=end,
                doc_id=doc_id,
            )
        )
        if end == n:
            break
        start += step

    return chunks
