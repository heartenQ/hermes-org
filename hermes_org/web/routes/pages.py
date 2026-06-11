"""Web UI page routes — serve Jinja2 templates."""

import logging
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.templating import Jinja2Templates

logger = logging.getLogger(__name__)

router = APIRouter(tags=["pages"])

# Template directory
_TEMPLATE_DIR = Path(__file__).parent.parent / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATE_DIR))


def _get_store():
    from hermes_org.rag.tool import _get_store
    return _get_store()


def _get_embedding_info():
    try:
        from hermes_org.rag.tool import _get_embed_fn
        from hermes_org.rag.embedding import EmbeddingManager
        return "auto (openai/local/fake)"
    except Exception:
        return "unknown"


@router.get("/")
async def dashboard(request: Request):
    """Dashboard page with system status and KB overview."""
    store = _get_store()
    total_chunks = store.count() if store else 0
    kbs = []
    if store:
        for kb_name in store.list_knowledge_bases():
            kbs.append({
                "name": kb_name,
                "description": "",
                "document_count": store.count(kb_name),
                "chunk_count": store.count(kb_name),
            })

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "kb_count": len(kbs),
            "total_chunks": total_chunks,
            "embedding_backend": _get_embedding_info(),
            "vector_backend": "sqlite",
            "kbs": kbs,
        },
    )


@router.get("/knowledge")
async def knowledge_list_page(request: Request):
    """Knowledge base list page."""
    store = _get_store()
    kbs = []
    if store:
        for kb_name in store.list_knowledge_bases():
            kbs.append({
                "name": kb_name,
                "description": "",
                "document_count": store.count(kb_name),
            })

    return templates.TemplateResponse(
        "knowledge_list.html",
        {"request": request, "kbs": kbs},
    )


@router.get("/knowledge/{kb_name}")
async def knowledge_detail_page(request: Request, kb_name: str):
    """Knowledge base detail page with upload and retrieval."""
    store = _get_store()

    docs = store.list_documents(kb_name) if store else []
    chunk_count = store.count(kb_name) if store else 0

    kb = {
        "name": kb_name,
        "description": "",
        "document_count": len(docs),
        "chunk_count": chunk_count,
    }

    return templates.TemplateResponse(
        "knowledge_detail.html",
        {
            "request": request,
            "kb": kb,
            "kb_name": kb_name,
            "documents": docs,
        },
    )


@router.get("/admin")
async def admin_page(request: Request):
    """Admin/management page."""
    store = _get_store()
    total_chunks = store.count() if store else 0
    kbs = []
    if store:
        for kb_name in store.list_knowledge_bases():
            kbs.append({
                "name": kb_name,
                "description": "",
                "document_count": store.count(kb_name),
                "chunk_count": store.count(kb_name),
            })

    return templates.TemplateResponse(
        "admin.html",
        {
            "request": request,
            "kb_count": len(kbs),
            "total_chunks": total_chunks,
            "kbs": kbs,
        },
    )
