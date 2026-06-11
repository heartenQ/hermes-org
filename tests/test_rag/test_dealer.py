"""Tests for hermes_org.rag.dealer — Dealer retrieval class."""

import hashlib
import math

import pytest


class TestDealer:
    """Test the simplified ragflow Dealer port."""

    @pytest.fixture
    def setup(self, temp_dir):
        """Set up a dealer with test data."""
        from hermes_org.rag.vector_store import SimpleVectorStore
        from hermes_org.rag.dealer import Dealer

        store = SimpleVectorStore(temp_dir / "test_dealer.db", dim=8)

        def _embed(text, dim=8):
            h = hashlib.md5(text.encode()).digest()
            vals = [(h[i % len(h)] / 127.5) - 1.0 for i in range(dim)]
            norm = math.sqrt(sum(v * v for v in vals))
            return [v / norm for v in vals]

        chunks = [
            {"chunk_id": "c1", "content": "Python is used for backend development", "doc_name": "tech.md", "kb_name": "kb1", "chunk_index": 0},
            {"chunk_id": "c2", "content": "Docker Compose for deployment", "doc_name": "ops.md", "kb_name": "kb1", "chunk_index": 0},
            {"chunk_id": "c3", "content": "Team uses Scrum methodology", "doc_name": "process.md", "kb_name": "kb2", "chunk_index": 0},
        ]
        vectors = [_embed(c["content"]) for c in chunks]
        store.insert(chunks, vectors)

        dealer = Dealer(store)
        return dealer, _embed

    def test_retrieval_basic(self, setup):
        """Should return relevant results for a query."""
        dealer, embed = setup
        result = dealer.retrieval(
            question="How to deploy applications?",
            embed_fn=embed,
            top_n=2,
        )
        assert result["total"] >= 1
        assert len(result["chunks"]) <= 2
        assert "score" in result["chunks"][0]
        assert "content" in result["chunks"][0]

    def test_retrieval_empty_query(self, setup):
        """Empty query should return empty result."""
        dealer, embed = setup
        result = dealer.retrieval(question="", embed_fn=embed)
        assert result["total"] == 0
        assert result["chunks"] == []

    def test_retrieval_whitespace_query(self, setup):
        """Whitespace-only query should return empty result."""
        dealer, embed = setup
        result = dealer.retrieval(question="   ", embed_fn=embed)
        assert result["total"] == 0

    def test_retrieval_with_kb_filter(self, setup):
        """Should filter by KB name."""
        dealer, embed = setup
        result = dealer.retrieval(
            question="process",
            embed_fn=embed,
            kb_names=["kb2"],
            top_n=5,
        )
        assert result["total"] >= 1
        for chunk in result["chunks"]:
            assert chunk["knowledge_base"] == "kb2"

    def test_retrieval_returns_correct_format(self, setup):
        """Result format should match the expected schema."""
        dealer, embed = setup
        result = dealer.retrieval(question="Python backend", embed_fn=embed)

        assert "total" in result
        assert "chunks" in result
        for chunk in result["chunks"]:
            assert "id" in chunk
            assert "content" in chunk
            assert "score" in chunk
            assert "doc_name" in chunk
            assert "knowledge_base" in chunk

    def test_rerank_by_model(self, setup):
        """Reranking should reorder results based on custom scores."""
        dealer, embed = setup

        # A rerank function that gives higher scores to later items
        def custom_rerank(query, texts):
            # Later index = higher score → should end up first after sort
            return [float(i) for i in range(len(texts))]

        chunks = [
            {"chunk_id": "a", "content": "First"},   # gets score 0
            {"chunk_id": "b", "content": "Second"},  # gets score 1
            {"chunk_id": "c", "content": "Third"},   # gets score 2
        ]
        reranked = dealer.rerank_by_model(custom_rerank, "test", chunks)
        assert reranked[0]["chunk_id"] == "c"  # Highest score (2)
        assert reranked[-1]["chunk_id"] == "a"  # Lowest score (0)

    def test_search_low_level(self, setup):
        """Low-level search should work with vector queries."""
        dealer, embed = setup
        query_vec = embed("deployment Docker")
        results = dealer.search(query_vec, top_n=2)
        assert len(results) <= 2
        for r in results:
            assert "score" in r
            assert "content" in r
