"""Team administration API routes."""

import logging

from fastapi import APIRouter, HTTPException, Request

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/admin", tags=["admin"])


@router.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "hermes-org"}


@router.get("/stats")
async def get_stats(request: Request):
    """Get system statistics."""
    store = None
    try:
        from hermes_org.rag.tool import _get_store
        store = _get_store()
    except Exception:
        pass

    return {
        "knowledge_bases": len(store.list_knowledge_bases()) if store else 0,
        "total_chunks": store.count() if store else 0,
    }
