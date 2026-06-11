"""Simple vector store using in-memory cosine similarity.

For production, this can be swapped for SQLite-vec or Infinity backends.
The default implementation stores vectors in memory and uses brute-force
cosine similarity — suitable for moderate-scale team knowledge bases.
"""

import json
import logging
import math
import sqlite3
import struct
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _serialize_vector(vec: list[float]) -> bytes:
    """Serialize a float list to bytes for SQLite storage."""
    return struct.pack(f">{len(vec)}f", *vec)


def _deserialize_vector(data: bytes) -> list[float]:
    """Deserialize bytes back to a float list."""
    count = len(data) // 4
    return list(struct.unpack(f">{count}f", data))


class SimpleVectorStore:
    """SQLite-backed vector store using brute-force cosine similarity.

    For teams with < 100k chunks, brute-force is fast enough and
    requires no additional dependencies. Can be upgraded to sqlite-vec
    for larger scale.

    Usage:
        store = SimpleVectorStore(Path("data/vectors.db"))
        store.insert(chunks, vectors)
        results = store.search(query_vector, top_k=5)
    """

    def __init__(self, db_path: Path, dim: int = 128):
        self.db_path = Path(db_path)
        self.dim = dim
        parent = self.db_path.parent
        parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
        )
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._create_tables()

    def _create_tables(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                doc_name TEXT NOT NULL,
                kb_name TEXT NOT NULL DEFAULT 'default',
                chunk_index INTEGER NOT NULL DEFAULT 0,
                vector BLOB NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_kb
                ON chunks(kb_name);

            CREATE INDEX IF NOT EXISTS idx_chunks_doc
                ON chunks(doc_name);
            """
        )

    def insert(self, chunks: list[dict], vectors: list[list[float]]) -> None:
        """Insert chunks with their vector embeddings.

        Args:
            chunks: List of chunk dicts (must have chunk_id, content, doc_name, kb_name).
            vectors: List of embedding vectors (same length as chunks).
        """
        if len(chunks) != len(vectors):
            raise ValueError(
                f"Mismatched lengths: {len(chunks)} chunks vs {len(vectors)} vectors"
            )

        rows = []
        for chunk, vec in zip(chunks, vectors):
            self.dim = len(vec)  # auto-detect dim
            rows.append((
                chunk["chunk_id"],
                chunk.get("content", ""),
                chunk.get("doc_name", "unknown"),
                chunk.get("kb_name", "default"),
                chunk.get("chunk_index", 0),
                _serialize_vector(vec),
            ))

        self._conn.executemany(
            """INSERT OR REPLACE INTO chunks (chunk_id, content, doc_name, kb_name, chunk_index, vector)
               VALUES (?, ?, ?, ?, ?, ?)""",
            rows,
        )
        self._conn.commit()

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        kb_name: str | None = None,
        min_score: float = -1.0,
    ) -> list[dict]:
        """Search for chunks most similar to the query vector.

        Uses brute-force: loads all vectors and computes cosine similarity.
        Suitable for < 100k chunks.

        Args:
            query_vector: The query embedding.
            top_k: Number of results to return.
            kb_name: Optional knowledge base filter.
            min_score: Minimum similarity score threshold.

        Returns:
            List of chunk dicts with an added 'score' field, sorted by score descending.
        """
        if kb_name:
            rows = self._conn.execute(
                "SELECT chunk_id, content, doc_name, kb_name, chunk_index, vector "
                "FROM chunks WHERE kb_name = ?",
                (kb_name,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT chunk_id, content, doc_name, kb_name, chunk_index, vector "
                "FROM chunks"
            ).fetchall()

        if not rows:
            return []

        # Compute scores
        scored = []
        for row in rows:
            vec = _deserialize_vector(row[5])
            score = _cosine_similarity(query_vector, vec)
            if score >= min_score:
                scored.append({
                    "chunk_id": row[0],
                    "content": row[1],
                    "doc_name": row[2],
                    "kb_name": row[3],
                    "chunk_index": row[4],
                    "score": score,
                })

        # Sort by score descending, take top_k
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def delete(self, chunk_ids: list[str]) -> None:
        """Delete chunks by their IDs.

        Args:
            chunk_ids: List of chunk IDs to remove.
        """
        placeholders = ",".join("?" * len(chunk_ids))
        self._conn.execute(
            f"DELETE FROM chunks WHERE chunk_id IN ({placeholders})",
            chunk_ids,
        )
        self._conn.commit()

    def delete_by_document(self, doc_name: str) -> None:
        """Delete all chunks from a specific document.

        Args:
            doc_name: Name of the document to remove.
        """
        self._conn.execute(
            "DELETE FROM chunks WHERE doc_name = ?", (doc_name,)
        )
        self._conn.commit()

    def delete_by_knowledge_base(self, kb_name: str) -> None:
        """Delete all chunks in a knowledge base.

        Args:
            kb_name: Name of the knowledge base to clear.
        """
        self._conn.execute(
            "DELETE FROM chunks WHERE kb_name = ?", (kb_name,)
        )
        self._conn.commit()

    def count(self, kb_name: str | None = None) -> int:
        """Return the number of chunks, optionally filtered by knowledge base."""
        if kb_name:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE kb_name = ?", (kb_name,)
            ).fetchone()
        else:
            row = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
        return row[0] if row else 0

    def list_knowledge_bases(self) -> list[str]:
        """List all unique knowledge base names."""
        rows = self._conn.execute(
            "SELECT DISTINCT kb_name FROM chunks ORDER BY kb_name"
        ).fetchall()
        return [r[0] for r in rows]

    def list_documents(self, kb_name: str | None = None) -> list[dict]:
        """List documents, optionally filtered by knowledge base."""
        if kb_name:
            rows = self._conn.execute(
                "SELECT DISTINCT doc_name, kb_name FROM chunks WHERE kb_name = ?",
                (kb_name,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT DISTINCT doc_name, kb_name FROM chunks"
            ).fetchall()
        return [{"doc_name": r[0], "kb_name": r[1]} for r in rows]

    def close(self) -> None:
        if self._conn:
            self._conn.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
