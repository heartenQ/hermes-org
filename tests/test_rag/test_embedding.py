"""Tests for hermes_org.rag.embedding — Embedding model management."""

import pytest


class TestEmbeddingManager:
    """Test embedding model management."""

    def test_fake_embedding_model(self):
        """Fake embedding should return deterministic vectors."""
        from tests.fakes.embedding import fake_embed

        v1 = fake_embed("hello world", dim=128)
        v2 = fake_embed("hello world", dim=128)
        v3 = fake_embed("different text", dim=128)

        assert len(v1) == 128
        assert v1 == v2  # Same text → same embedding
        assert v1 != v3  # Different text → different embedding

    def test_fake_embedding_unit_length(self):
        """Fake embeddings should be normalized to unit length."""
        from tests.fakes.embedding import fake_embed

        v = fake_embed("test", dim=64)
        norm = sum(x * x for x in v) ** 0.5
        assert abs(norm - 1.0) < 1e-6

    def test_fake_embedding_batch(self):
        """Batch embedding should match individual embeddings."""
        from tests.fakes.embedding import fake_embed, fake_embed_batch

        texts = ["text one", "text two", "text three"]
        batch = fake_embed_batch(texts, dim=64)
        individual = [fake_embed(t, dim=64) for t in texts]

        assert len(batch) == len(texts)
        for b, i in zip(batch, individual):
            assert b == i

    def test_cosine_similarity(self):
        """Cosine similarity should be correct."""
        from tests.fakes.embedding import cosine_similarity

        # Same vectors → 1.0
        v = [1.0, 0.0, 0.0]
        assert abs(cosine_similarity(v, v) - 1.0) < 1e-6

        # Orthogonal vectors → 0.0
        a = [1.0, 0.0]
        b = [0.0, 1.0]
        assert abs(cosine_similarity(a, b)) < 1e-6

    def test_embedding_manager_fake_backend(self):
        """EmbeddingManager with fake backend should encode text."""
        from hermes_org.rag.embedding import EmbeddingManager
        from tests.fakes.embedding import fake_embed, fake_embed_batch

        mgr = EmbeddingManager(backend="fake", dim=64)
        mgr._encode_fn = lambda t: fake_embed(t, dim=64)
        mgr._encode_batch_fn = lambda texts: fake_embed_batch(texts, dim=64)

        vec = mgr.encode("hello")
        assert len(vec) == 64

        batch = mgr.encode_batch(["hello", "world"])
        assert len(batch) == 2
        assert len(batch[0]) == 64

    def test_embedding_manager_unknown_backend_raises(self):
        """Unknown backend should raise ValueError."""
        from hermes_org.rag.embedding import EmbeddingManager

        with pytest.raises(ValueError):
            EmbeddingManager(backend="nonexistent_backend_xyz")
