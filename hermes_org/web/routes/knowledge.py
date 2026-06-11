"""Knowledge base management API routes.

Supports both JSON API responses and htmx partial HTML responses.
"""

import logging

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["knowledge"])


def _get_store():
    from hermes_org.rag.tool import _get_store
    return _get_store()


def _render_kb_list(store) -> str:
    """Render the KB list as an HTML fragment for htmx."""
    from fastapi.templating import Jinja2Templates
    from pathlib import Path

    _TEMPLATE_DIR = Path(__file__).parent.parent / "templates"
    templates = Jinja2Templates(directory=str(_TEMPLATE_DIR))

    kbs = []
    if store:
        for kb_name in store.list_knowledge_bases():
            kbs.append({
                "name": kb_name,
                "description": "",
                "document_count": store.count(kb_name),
            })

    return templates.get_template("knowledge_list_items.html").render(kbs=kbs)


# In-memory KB metadata store
_kb_registry: dict[str, dict] = {}


@router.get("/knowledge")
async def list_knowledge_bases(request: Request):
    """List all knowledge bases (JSON or HTML based on Accept header)."""
    store = _get_store()
    kbs = []
    seen = set()

    for kb_name in store.list_knowledge_bases() if store else []:
        meta = _kb_registry.get(kb_name, {})
        kbs.append({
            "name": kb_name,
            "description": meta.get("description", ""),
            "document_count": store.count(kb_name) if store else 0,
        })
        seen.add(kb_name)

    for name, meta in _kb_registry.items():
        if name not in seen:
            kbs.append({
                "name": name,
                "description": meta.get("description", ""),
                "document_count": 0,
            })

    return kbs


def _is_htmx(request: Request) -> bool:
    """Check if the request is from htmx (browser) or JSON API client."""
    return request.headers.get("HX-Request", "") == "true"


@router.post("/knowledge", status_code=201)
async def create_knowledge_base(
    request: Request,
    name: str = Form(None),
    description: str = Form(""),
):
    """Create a new knowledge base. Supports JSON and form data."""
    # If form data wasn't parsed (JSON request), try JSON body
    if name is None:
        try:
            body = await request.json()
            name = body.get("name", "").strip()
            description = body.get("description", "")
        except Exception:
            pass

    name = (name or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="Knowledge base name is required")
    if name in _kb_registry:
        raise HTTPException(status_code=409, detail="Knowledge base already exists")

    _kb_registry[name] = {
        "name": name,
        "description": description or "",
    }
    logger.info("Created knowledge base: %s", name)

    # Return HTML for browser/htmx, JSON for API
    if _is_htmx(request):
        store = _get_store()
        html = _render_kb_list(store)
        return HTMLResponse(html, status_code=201)
    return _kb_registry[name]


@router.delete("/knowledge/{kb_name}")
async def delete_knowledge_base(request: Request, kb_name: str):
    """Delete a knowledge base and all its documents."""
    store = _get_store()
    if kb_name not in _kb_registry and (store is None or store.count(kb_name) == 0):
        raise HTTPException(status_code=404, detail="Knowledge base not found")

    if store:
        store.delete_by_knowledge_base(kb_name)
    _kb_registry.pop(kb_name, None)
    logger.info("Deleted knowledge base: %s", kb_name)

    # Return HTML for browser, JSON for API
    if _is_htmx(request):
        html = _render_kb_list(store)
        return HTMLResponse(html)
    return {"status": "deleted", "name": kb_name}


@router.get("/knowledge/{kb_name}")
async def get_knowledge_base(kb_name: str):
    """Get knowledge base details including document list."""
    store = _get_store()
    meta = _kb_registry.get(kb_name)
    if not meta and (store is None or store.count(kb_name) == 0):
        raise HTTPException(status_code=404, detail="Knowledge base not found")

    docs = store.list_documents(kb_name) if store else []
    return {
        "name": kb_name,
        "description": meta.get("description", "") if meta else "",
        "document_count": len(docs),
        "documents": docs,
    }
