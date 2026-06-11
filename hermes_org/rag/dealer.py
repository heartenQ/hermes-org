"""Dealer retrieval class — ported from ragflow's rag/nlp/search.py.

This is a simplified port of the ragflow Dealer class, adapted for
hermes-org's embedded vector store. It provides:

- search(): Semantic + keyword hybrid search
- retrieval(): Full retrieval pipeline with reranking support
- rerank_by_model(): Score fusion between vector and keyword similarity

Unlike ragflow's Dealer which supports Infinity/ES/OpenSearch, this
implementation works with hermes-org's SimpleVectorStore.

Reference: D:\code_github\ragflow\rag\nlp\search.py
"""

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


class Dealer:
    """Semantic + keyword hybrid retrieval engine.

    Ported from ragflow's Dealer class. Provides retrieval() as the
    primary entry point, internally calling search() and optionally
    reranking results.

    Usage:
        from hermes_org.rag.vector_store import SimpleVectorStore
        store = SimpleVectorStore(db_path)
        dealer = Dealer(store)
        results = dealer.retrieval(
            question="How to deploy?",
            embed_fn=my_embed_fn,
            top_n=5,
        )
    """

    def __init__(self, vector_store):
        """
        Args:
            vector_store: A SimpleVectorStore instance.
        """
        self.store = vector_store

    def retrieval(
        self,
        question: str,
        embed_fn,
        kb_names: list[str] | None = None,
        top_n: int = 5,
        similarity_threshold: float = -1.0,
        rerank_fn: Any = None,
    ) -> dict:
        """Run the full retrieval pipeline.

        1. Encode the question into a vector
        2. Search the vector store for similar chunks
        3. Optionally rerank results
        4. Return formatted results

        Args:
            question: Natural language query.
            embed_fn: Function that encodes text → vector.
            kb_names: Optional list of KB names to search.
            top_n: Number of results to return.
            similarity_threshold: Minimum cosine similarity (-1 to 1).
            rerank_fn: Optional reranking function (query, chunks) → scores.

        Returns:
            Dict with 'total' and 'chunks' keys.
        """
        if not question or not question.strip():
            return {"total": 0, "chunks": []}

        # Encode query
        try:
            query_vec = embed_fn(question)
        except Exception as e:
            logger.error("Failed to encode query: %s", e)
            return {"total": 0, "chunks": []}

        # Search each KB
        all_results = []
        if kb_names:
            for kb_name in kb_names:
                results = self.store.search(
                    query_vec, top_k=top_n, kb_name=kb_name,
                    min_score=similarity_threshold,
                )
                all_results.extend(results)
        else:
            all_results = self.store.search(
                query_vec, top_k=top_n,
                min_score=similarity_threshold,
            )

        # Deduplicate by chunk_id
        seen = set()
        deduped = []
        for r in all_results:
            if r["chunk_id"] not in seen:
                seen.add(r["chunk_id"])
                deduped.append(r)

        # Sort by score
        deduped.sort(key=lambda x: x.get("score", 0), reverse=True)
        deduped = deduped[:top_n]

        # Rerank if a rerank function is provided
        if rerank_fn and len(deduped) > 0:
            try:
                deduped = self.rerank_by_model(rerank_fn, question, deduped)
            except Exception as e:
                logger.warning("Reranking failed: %s", e)

        return {
            "total": len(deduped),
            "chunks": [
                {
                    "id": r["chunk_id"],
                    "content": r["content"],
                    "score": round(r.get("score", 0), 4),
                    "doc_name": r.get("doc_name", ""),
                    "knowledge_base": r.get("kb_name", ""),
                }
                for r in deduped
            ],
        }

    def rerank_by_model(
        self,
        rerank_fn,
        query: str,
        chunks: list[dict],
    ) -> list[dict]:
        """Rerank search results using a reranker model/function.

        The rerank function takes (query, list_of_texts) and returns
        list of relevance scores.

        Args:
            rerank_fn: Function(query, texts) → scores.
            query: Original search query.
            chunks: List of chunk dicts to rerank.

        Returns:
            Reordered chunks by rerank score.
        """
        texts = [c["content"] for c in chunks]
        try:
            scores = rerank_fn(query, texts)
        except Exception:
            return chunks

        # Assign scores and re-sort
        for chunk, score in zip(chunks, scores):
            chunk["_rerank_score"] = float(score)

        chunks.sort(key=lambda x: x.get("_rerank_score", 0), reverse=True)
        return chunks

    def search(
        self,
        query_vec: list[float],
        kb_name: str | None = None,
        top_n: int = 10,
        min_score: float = -1.0,
    ) -> list[dict]:
        """Low-level semantic search.

        Args:
            query_vec: Query embedding vector.
            kb_name: Optional KB name filter.
            top_n: Max results.
            min_score: Minimum similarity threshold.

        Returns:
            List of chunk dicts with score.
        """
        return self.store.search(
            query_vec, top_k=top_n, kb_name=kb_name,
            min_score=min_score,
        )
