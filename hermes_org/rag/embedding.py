"""Embedding model management for RAG.

Supports multiple embedding backends:
- openai: OpenAI text-embedding API (recommended for production)
- local: Local sentence-transformers model (no API calls)
- fake: Deterministic fake embeddings for testing

The EmbeddingManager provides a uniform interface regardless of backend.
Auto-detects the best available backend based on configuration and environment.
"""

import logging
from typing import Callable, Optional

logger = logging.getLogger(__name__)


class EmbeddingManager:
    """Manages text embedding operations with pluggable backends.

    Usage:
        # Auto-detect best backend
        mgr = EmbeddingManager()

        # Explicit backend
        mgr = EmbeddingManager(backend="local", model="BAAI/bge-small-zh-v1.5")

        # For testing
        mgr = EmbeddingManager(backend="fake", dim=128)

        vec = mgr.encode("hello world")
        batch = mgr.encode_batch(["hello", "world"])
    """

    VALID_BACKENDS = {"auto", "openai", "local", "fake"}

    def __init__(
        self,
        backend: str = "auto",
        dim: int = 128,
        model: Optional[str] = None,
    ):
        if backend not in self.VALID_BACKENDS:
            raise ValueError(
                f"Unknown embedding backend '{backend}'. "
                f"Valid options: {', '.join(sorted(self.VALID_BACKENDS))}"
            )

        self.backend = backend
        self.dim = dim
        self.model = model
        self._encode_fn: Callable[[str], list[float]]
        self._encode_batch_fn: Callable[[list[str]], list[list[float]]]

        if backend == "auto":
            self._init_auto()
        elif backend == "openai":
            self._init_openai()
        elif backend == "local":
            self._init_local()
        elif backend == "fake":
            self._init_fake()

    def _init_auto(self) -> None:
        """Auto-detect the best available embedding backend.

        Priority: openai (if API key set) → local (if sentence-transformers) → fake
        """
        import os

        # Check for OpenAI
        if os.getenv("OPENAI_API_KEY") or os.getenv("EMBEDDING_API_KEY"):
            logger.info("OpenAI API key found, using OpenAI embeddings")
            try:
                self._init_openai()
                self.backend = "openai"
                return
            except Exception as e:
                logger.warning("Failed to init OpenAI embeddings: %s", e)

        # Check for sentence-transformers
        try:
            import sentence_transformers  # noqa: F401
            logger.info("sentence-transformers available, using local embeddings")
            self._init_local()
            self.backend = "local"
            return
        except ImportError:
            pass

        # Fall back to fake
        logger.info("No embedding backend available, using fake (testing-only)")
        self._init_fake()
        self.backend = "fake"

    def _init_openai(self) -> None:
        """Initialize OpenAI embedding backend."""
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "openai package is required for OpenAI embeddings. "
                "Install with: pip install openai"
            )

        import os
        api_key = os.getenv("EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("EMBEDDING_BASE_URL") or os.getenv("OPENAI_BASE_URL")

        client_kwargs = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url

        client = OpenAI(**client_kwargs)
        model = self.model or "text-embedding-3-small"

        def _embed(text: str) -> list[float]:
            resp = client.embeddings.create(model=model, input=text)
            self.dim = len(resp.data[0].embedding)
            return resp.data[0].embedding

        def _embed_batch(texts: list[str]) -> list[list[float]]:
            resp = client.embeddings.create(model=model, input=texts)
            sorted_data = sorted(resp.data, key=lambda d: d.index)
            result = [d.embedding for d in sorted_data]
            if result:
                self.dim = len(result[0])
            return result

        self._encode_fn = _embed
        self._encode_batch_fn = _embed_batch
        self.model = model
        logger.info("Initialized OpenAI embedding backend (model=%s)", model)

    def _init_local(self) -> None:
        """Initialize local sentence-transformers embedding backend.

        Supports Chinese-optimized models like BAAI/bge-small-zh-v1.5.
        """
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers is required for local embeddings. "
                "Install with: pip install sentence-transformers"
            )

        # Default to a bilingual model that handles both Chinese and English
        model_name = self.model or "BAAI/bge-small-zh-v1.5"
        logger.info("Loading local embedding model: %s", model_name)

        sbert_model = SentenceTransformer(model_name)
        self.dim = sbert_model.get_sentence_embedding_dimension()
        self.model = model_name

        def _embed(text: str) -> list[float]:
            return sbert_model.encode(text, normalize_embeddings=True).tolist()

        def _embed_batch(texts: list[str]) -> list[list[float]]:
            embeddings = sbert_model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return embeddings.tolist()

        self._encode_fn = _embed
        self._encode_batch_fn = _embed_batch
        logger.info(
            "Initialized local embedding backend (model=%s, dim=%d)",
            model_name,
            self.dim,
        )

    def _init_fake(self) -> None:
        """Initialize fake (deterministic) embedding backend for testing."""
        import hashlib
        import struct

        def _embed(text: str) -> list[float]:
            text_bytes = text.encode("utf-8")
            hasher = hashlib.sha256()
            hasher.update(text_bytes)
            seed = hasher.digest()

            values = []
            for i in range(self.dim):
                h = hashlib.sha256()
                h.update(seed + struct.pack("<I", i))
                digest = h.digest()
                val = struct.unpack("<i", digest[:4])[0] / (2**31)
                values.append(max(-1.0, min(1.0, val)))

            norm = sum(v * v for v in values) ** 0.5
            if norm > 0:
                values = [v / norm for v in values]
            return values

        self._encode_fn = _embed
        self._encode_batch_fn = lambda texts: [_embed(t) for t in texts]
        logger.info("Initialized fake embedding backend (dim=%d, testing-only)", self.dim)

    def encode(self, text: str) -> list[float]:
        """Encode a single text to an embedding vector."""
        return self._encode_fn(text)

    def encode_batch(self, texts: list[str]) -> list[list[float]]:
        """Encode multiple texts to embedding vectors."""
        if not texts:
            return []
        return self._encode_batch_fn(texts)

    @property
    def dimension(self) -> int:
        """Return the embedding dimension (auto-detected from the backend)."""
        return self.dim
