"""Tests for hermes_org.rag.vector_store — Vector storage and retrieval."""

import json
import math
from pathlib import Path

import pytest


class TestVectorStore:
    """Test vector store operations."""

    @pytest.fixture
    def embedding_fn(self):
        """Simple deterministic embedding for testing."""
        import hashlib
        def _embed(text: str, dim: int = 8) -> list[float]:
            h = hashlib.md5(text.encode()).digest()
            # Generate dim values
            vals = []
            for i in range(dim):
                byte_val = h[i % len(h)]
                vals.append((byte_val / 127.5) - 1.0)
            # Normalize
            norm = math.sqrt(sum(v * v for v in vals))
            return [v / norm for v in vals]
        return _embed

    def test_insert_and_search(self, temp_dir, embedding_fn):
        """Should insert chunks and retrieve them by similarity."""
        from hermes_org.rag.vector_store import SimpleVectorStore

        store = SimpleVectorStore(temp_dir / "vectors.db")

        chunks = [
            {
                "chunk_id": "c1",
                "content": "Python is a programming language",
                "doc_name": "doc1.md",
                "kb_name": "default",
                "chunk_index": 0,
            },
            {
                "chunk_id": "c2",
                "content": "Cooking pasta is an art",
                "doc_name": "doc2.md",
                "kb_name": "default",
                "chunk_index": 0,
            },
        ]
        vectors = [embedding_fn(c["content"]) for c in chunks]
        store.insert(chunks, vectors)

        # Search for Python-related content
        query_vec = embedding_fn("Python programming")
        results = store.search(query_vec, top_k=2)

        assert len(results) > 0
        # The Python chunk should be first
        assert "Python" in results[0]["content"]

    def test_search_returns_top_k(self, temp_dir, embedding_fn):
        """Should return exactly top_k results."""
        from hermes_org.rag.vector_store import SimpleVectorStore

        store = SimpleVectorStore(temp_dir / "vectors.db")

        chunks = []
        vectors = []
        for i in range(10):
            chunks.append({
                "chunk_id": f"c{i}",
                "content": f"Document chunk number {i}",
                "doc_name": f"doc{i}.md",
                "kb_name": "default",
                "chunk_index": i,
            })
            vectors.append(embedding_fn(chunks[-1]["content"]))

        store.insert(chunks, vectors)

        query_vec = embedding_fn("chunk number 5")
        results = store.search(query_vec, top_k=3)
        assert len(results) == 3

    def test_search_no_results(self, temp_dir, embedding_fn):
        """Empty store should return empty list."""
        from hermes_org.rag.vector_store import SimpleVectorStore

        store = SimpleVectorStore(temp_dir / "vectors.db")
        results = store.search(embedding_fn("anything"), top_k=5)
        assert results == []

    def test_delete_chunks(self, temp_dir, embedding_fn):
        """Should be able to delete chunks by IDs."""
        from hermes_org.rag.vector_store import SimpleVectorStore

        store = SimpleVectorStore(temp_dir / "vectors.db")

        chunks = [
            {"chunk_id": "c1", "content": "Content 1", "doc_name": "d1", "kb_name": "kb", "chunk_index": 0},
            {"chunk_id": "c2", "content": "Content 2", "doc_name": "d1", "kb_name": "kb", "chunk_index": 1},
        ]
        vectors = [embedding_fn(c["content"]) for c in chunks]
        store.insert(chunks, vectors)

        store.delete(["c1"])

        results = store.search(embedding_fn("Content"), top_k=5)
        assert len(results) == 1
        assert results[0]["chunk_id"] == "c2"

    def test_filter_by_kb_name(self, temp_dir, embedding_fn):
        """Should filter results by knowledge base name."""
        from hermes_org.rag.vector_store import SimpleVectorStore

        store = SimpleVectorStore(temp_dir / "vectors.db")

        kb1 = [
            {"chunk_id": "k1c1", "content": "KB1 content", "doc_name": "d1", "kb_name": "kb1", "chunk_index": 0},
        ]
        kb2 = [
            {"chunk_id": "k2c1", "content": "KB2 different content", "doc_name": "d2", "kb_name": "kb2", "chunk_index": 0},
        ]

        store.insert(kb1, [embedding_fn(kb1[0]["content"])])
        store.insert(kb2, [embedding_fn(kb2[0]["content"])])

        results = store.search(embedding_fn("content"), top_k=5, kb_name="kb1")
        assert len(results) == 1
        assert results[0]["kb_name"] == "kb1"

    def test_count(self, temp_dir, embedding_fn):
        """Should return correct chunk count."""
        from hermes_org.rag.vector_store import SimpleVectorStore

        store = SimpleVectorStore(temp_dir / "vectors.db")
        assert store.count() == 0

        chunks = [
            {"chunk_id": "c1", "content": "One", "doc_name": "d1", "kb_name": "kb", "chunk_index": 0},
            {"chunk_id": "c2", "content": "Two", "doc_name": "d1", "kb_name": "kb", "chunk_index": 1},
        ]
        store.insert(chunks, [embedding_fn(c["content"]) for c in chunks])
        assert store.count() == 2

    def test_list_knowledge_bases(self, temp_dir, embedding_fn):
        """Should list all unique knowledge base names."""
        from hermes_org.rag.vector_store import SimpleVectorStore

        store = SimpleVectorStore(temp_dir / "vectors.db")

        chunks = [
            {"chunk_id": "c1", "content": "A", "doc_name": "d1", "kb_name": "team_a", "chunk_index": 0},
            {"chunk_id": "c2", "content": "B", "doc_name": "d2", "kb_name": "team_b", "chunk_index": 0},
            {"chunk_id": "c3", "content": "C", "doc_name": "d3", "kb_name": "team_a", "chunk_index": 1},
        ]
        store.insert(chunks, [embedding_fn(c["content"]) for c in chunks])

        kbs = store.list_knowledge_bases()
        assert "team_a" in kbs
        assert "team_b" in kbs
        assert len(kbs) == 2
