"""Document chunking for RAG ingestion.

Splits documents into overlapping chunks suitable for embedding and retrieval.
Supports plain text and markdown. Preserves Chinese character boundaries.
"""

import re
import uuid
from typing import Any


def chunk_text(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
) -> list[str]:
    """Split text into overlapping chunks of approximately chunk_size characters.

    Attempts to split on natural boundaries (paragraph breaks, then sentences,
    then words) to avoid breaking mid-thought.

    Args:
        text: The input text to chunk.
        chunk_size: Target maximum chunk size in characters.
        chunk_overlap: Number of characters to overlap between chunks.

    Returns:
        List of text chunks.
    """
    text = text.strip()
    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            # Try to find a natural boundary to split on
            # Priority: paragraph break > line break > sentence > space
            window = text[start:end]
            split_point = _find_split_point(window, chunk_overlap)
            if split_point is not None:
                end = start + split_point

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # Next chunk starts with overlap
        start = max(start + 1, end - chunk_overlap)
        if start >= len(text):
            break

    return chunks


def _find_split_point(window: str, min_offset: int) -> int | None:
    """Find the best point to split within the window.

    Returns the character offset of the split point, or None if no good point found.
    """
    # Try paragraph break (double newline)
    for pattern in ["\n\n", "\n", "。", ". ", "! ", "? ", " "]:
        # Find the LAST occurrence of the pattern for largest chunks
        pos = window.rfind(pattern)
        if pos > 0:
            return pos + len(pattern)
    return None


def chunk_document(
    text: str,
    doc_name: str,
    kb_name: str = "default",
    chunk_size: int = 512,
    chunk_overlap: int = 50,
) -> list[dict[str, Any]]:
    """Chunk a document and return metadata-rich chunk dicts.

    Each chunk dict includes:
        chunk_id: Unique ID for this chunk
        content: The chunk text
        chunk_index: 0-based index within the document
        doc_name: Source document name
        kb_name: Knowledge base name

    Args:
        text: Document text content.
        doc_name: Name of the source document.
        kb_name: Name of the knowledge base.
        chunk_size: Target chunk size.
        chunk_overlap: Overlap between chunks.

    Returns:
        List of chunk dicts.
    """
    text_chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return [
        {
            "chunk_id": str(uuid.uuid4()),
            "content": chunk,
            "chunk_index": idx,
            "doc_name": doc_name,
            "kb_name": kb_name,
        }
        for idx, chunk in enumerate(text_chunks)
    ]
