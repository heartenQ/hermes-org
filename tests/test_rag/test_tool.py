"""Tests for hermes_org.rag.tool — ragflow_retrieve tool registration."""

import pytest


class TestRagflowRetrieveTool:
    """Test the ragflow_retrieve tool."""

    def test_tool_is_registered(self, test_config):
        """The ragflow_retrieve tool should be registered."""
        # Import triggers tool registration
        from hermes_org.rag.tool import ragflow_retrieve

        # Just verify the function is callable
        assert callable(ragflow_retrieve)

    def test_tool_accepts_parameters(self, test_config):
        """Should accept query, kb_name, and top_k parameters."""
        from hermes_org.rag.tool import ragflow_retrieve

        # Verify the function signature
        import inspect
        sig = inspect.signature(ragflow_retrieve)
        params = list(sig.parameters.keys())
        assert "query" in params
        assert "kb_name" in params
        assert "top_k" in params

    def test_tool_returns_valid_format(self, test_config, temp_dir):
        """Should return the expected response format."""
        from hermes_org.rag.tool import ragflow_retrieve
        from hermes_org.rag.vector_store import SimpleVectorStore

        # Set up a store with test data (use same dim as embeddings)
        store_path = temp_dir / "vectors.db"

        import hashlib, math

        DIM = 8

        def _embed(text: str, dim: int = DIM) -> list[float]:
            h = hashlib.md5(text.encode()).digest()
            vals = [(h[i % len(h)] / 127.5) - 1.0 for i in range(dim)]
            norm = math.sqrt(sum(v * v for v in vals))
            return [v / norm for v in vals]

        store = SimpleVectorStore(store_path, dim=DIM)

        chunks = [
            {"chunk_id": "c1", "content": "The code review process requires two approvals", "doc_name": "process.md", "kb_name": "team_docs", "chunk_index": 0},
            {"chunk_id": "c2", "content": "Deployments happen every Tuesday", "doc_name": "releases.md", "kb_name": "team_docs", "chunk_index": 0},
        ]
        store.insert(chunks, [_embed(c["content"]) for c in chunks])

        result = ragflow_retrieve(
            query="code review approvals",
            kb_name="team_docs",
            top_k=1,
            _store=store,
            _embed_fn=_embed,
        )

        assert "total" in result
        assert "chunks" in result
        assert result["total"] >= 1
        assert len(result["chunks"]) == 1
        assert "content" in result["chunks"][0]
        assert "score" in result["chunks"][0]
        assert "doc_name" in result["chunks"][0]

    def test_tool_empty_result(self, test_config, temp_dir):
        """Should return empty result when no chunks match."""
        from hermes_org.rag.tool import ragflow_retrieve
        from hermes_org.rag.vector_store import SimpleVectorStore

        store = SimpleVectorStore(temp_dir / "empty.db")
        result = ragflow_retrieve(
            query="nothing here",
            _store=store,
            _embed_fn=lambda t: [0.0] * 8,
        )
        assert result["total"] == 0
        assert result["chunks"] == []

    def test_tool_handles_missing_kb(self, test_config, temp_dir):
        """Should handle query on nonexistent knowledge base gracefully."""
        from hermes_org.rag.tool import ragflow_retrieve
        from hermes_org.rag.vector_store import SimpleVectorStore

        store = SimpleVectorStore(temp_dir / "test.db")
        result = ragflow_retrieve(
            query="test query",
            kb_name="nonexistent_kb",
            _store=store,
            _embed_fn=lambda t: [0.0] * 8,
        )
        assert result["total"] == 0
