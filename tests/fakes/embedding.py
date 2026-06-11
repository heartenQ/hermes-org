"""Fake embedding model for testing.

Provides a deterministic, lightweight embedding function that returns
fixed vectors based on text content hash. No API calls needed.
"""

import hashlib
import struct


def fake_embed(text: str, dim: int = 128) -> list[float]:
    """Generate a deterministic fake embedding for the given text.

    Uses SHA-256 hash of the text to seed pseudo-random-looking but
    fully deterministic vectors. Same text always produces the same vector.

    Args:
        text: The text to embed.
        dim: Desired vector dimension (default 128).

    Returns:
        A list of floats in roughly [-1, 1] range.
    """
    # Use SHA-256 to get deterministic bytes
    if isinstance(text, str):
        text_bytes = text.encode("utf-8")
    else:
        text_bytes = str(text).encode("utf-8")

    hasher = hashlib.sha256()
    hasher.update(text_bytes)
    seed = hasher.digest()

    # Generate dim values from the seed by iterating
    values = []
    for i in range(dim):
        # Mix in position index
        h = hashlib.sha256()
        h.update(seed + struct.pack("<I", i))
        digest = h.digest()
        # Use first 4 bytes as a float in [-1, 1]
        val = struct.unpack("<i", digest[:4])[0] / (2**31)
        values.append(max(-1.0, min(1.0, val)))

    # Normalize to unit length
    norm = sum(v * v for v in values) ** 0.5
    if norm > 0:
        values = [v / norm for v in values]

    return values


def fake_embed_batch(texts: list[str], dim: int = 128) -> list[list[float]]:
    """Generate fake embeddings for a batch of texts.

    Args:
        texts: List of texts to embed.
        dim: Desired vector dimension.

    Returns:
        List of embedding vectors.
    """
    return [fake_embed(t, dim) for t in texts]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)
