"""ragflow_retrieve tool — embedded RAG knowledge retrieval.

Registers with the hermes tool registry so the AIAgent can call it
during conversations to look up domain knowledge.

The tool searches the team knowledge base and returns relevant
document chunks previously ingested via the web UI or conversational
/learn command.
"""

import logging
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

# Tool schema for hermes registry
RAGFLOW_RETRIEVE_SCHEMA = {
    "name": "ragflow_retrieve",
    "description": (
        "搜索团队知识库，返回与查询相关的文档片段。"
        "当需要团队特定知识、文档内容、流程规范等信息时使用此工具。"
        "知识库包含通过 Web 管理界面或对话摄入的团队文档。"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "自然语言检索查询。越具体越好。例如：'部署流程'、'代码审查规范'",
            },
            "kb_name": {
                "type": "string",
                "description": "知识库名称。不指定则搜索所有知识库。",
            },
            "top_k": {
                "type": "integer",
                "description": "返回结果数量，默认5，最大10。",
            },
        },
        "required": ["query"],
    },
}


def ragflow_retrieve(
    query: str,
    kb_name: str | None = None,
    top_k: int = 5,
    _store: Any = None,
    _embed_fn: Callable[[str], list[float]] | None = None,
) -> dict:
    """Search the team knowledge base for relevant documents.

    This tool lets the agent look up domain knowledge during conversations.
    It searches the vector store using semantic similarity.

    Args:
        query: Natural language search query.
        kb_name: Optional knowledge base filter.
        top_k: Number of results (max 10).
        _store: Injection point for testing.
        _embed_fn: Injection point for testing.

    Returns:
        Dict with total count and list of chunk results.
    """
    try:
        from hermes_org.rag.embedding import EmbeddingManager
        from hermes_org.rag.vector_store import SimpleVectorStore

        store = _store or _get_store()
        do_embed = _embed_fn or _get_embed_fn()

        if store is None:
            logger.warning("ragflow_retrieve: No vector store available")
            return {"total": 0, "chunks": []}

        try:
            query_vec = do_embed(query)
        except Exception as e:
            logger.error("Failed to embed query: %s", e)
            return {"total": 0, "chunks": []}

        results = store.search(
            query_vector=query_vec,
            top_k=min(top_k, 10),
            kb_name=kb_name,
        )

        return {
            "total": len(results),
            "chunks": [
                {
                    "id": r["chunk_id"],
                    "content": r["content"],
                    "score": round(r["score"], 4),
                    "doc_name": r["doc_name"],
                    "knowledge_base": r["kb_name"],
                }
                for r in results
            ],
        }
    except Exception as e:
        logger.exception("ragflow_retrieve failed: %s", e)
        return {"total": 0, "chunks": []}


# ── Internal state ─────────────────────────────────────────────────────────

_store_instance: Optional[Any] = None
_embed_manager: Optional[Any] = None


def _get_store():
    """Get or create the shared vector store instance."""
    global _store_instance
    if _store_instance is None:
        try:
            from hermes_org.config import get_config
            from hermes_org.rag.vector_store import SimpleVectorStore

            config = get_config()
            db_path = config.vector_store_path / "vectors.db"
            _store_instance = SimpleVectorStore(db_path)
        except Exception as e:
            logger.warning("Could not create vector store: %s", e)
    return _store_instance


def _get_embed_fn():
    """Get or create the shared embedding function."""
    global _embed_manager
    if _embed_manager is None:
        try:
            from hermes_org.rag.embedding import EmbeddingManager

            _embed_manager = EmbeddingManager(backend="auto", dim=128)
        except Exception as e:
            logger.warning("Could not create embedding manager: %s", e)
            # Fall back to fake backend
            try:
                _embed_manager = EmbeddingManager(backend="fake", dim=128)
            except Exception:
                pass
    if _embed_manager:
        return _embed_manager.encode
    return None


def reset_tool_state() -> None:
    """Reset cached store and embedding instances for testing."""
    global _store_instance, _embed_manager
    _store_instance = None
    _embed_manager = None


# ── Hermes Tool Registry Integration ────────────────────────────────────────

def register_tool():
    """Register ragflow_retrieve with the hermes tool registry.

    Call this during app initialization to make the tool available
    to the AIAgent. Safe to call multiple times.

    Returns True if registration succeeded, False otherwise.
    """
    try:
        from tools.registry import registry

        registry.register(
            name="ragflow_retrieve",
            toolset="ragflow",
            schema=RAGFLOW_RETRIEVE_SCHEMA,
            handler=ragflow_retrieve,
            description=RAGFLOW_RETRIEVE_SCHEMA["description"],
            emoji="🔍",
        )
        logger.info("Registered ragflow_retrieve tool with hermes registry")
        return True
    except ImportError:
        logger.warning(
            "hermes tool registry not available, "
            "ragflow_retrieve not registered"
        )
        return False
    except Exception as e:
        logger.error("Failed to register ragflow_retrieve tool: %s", e)
        return False


def unregister_tool():
    """Remove ragflow_retrieve from the hermes tool registry."""
    try:
        from tools.registry import registry

        registry.deregister("ragflow_retrieve")
        logger.info("Deregistered ragflow_retrieve tool")
    except Exception as e:
        logger.debug("Could not deregister ragflow_retrieve: %s", e)
