"""Document upload and management API routes.

Supports JSON API and htmx partial HTML responses for the web UI.
"""

import logging

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from pathlib import Path

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/knowledge/{kb_name}", tags=["documents"])

ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx", ".csv", ".json", ".yaml", ".yml"}


def _get_store():
    from hermes_org.rag.tool import _get_store
    return _get_store()


def _get_embed_fn():
    from hermes_org.rag.tool import _get_embed_fn
    return _get_embed_fn()


def _get_templates():
    from fastapi.templating import Jinja2Templates
    return Jinja2Templates(directory=str(Path(__file__).parent.parent / "templates"))


@router.post("/documents", status_code=201)
async def upload_document(request: Request, kb_name: str, file: UploadFile = File(...)):
    """Upload a document to a knowledge base."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    ext = "." + file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot decode {file.filename} as text. Ensure UTF-8 encoding.",
        )

    if not text.strip():
        raise HTTPException(status_code=400, detail="Empty file content")

    from hermes_org.rag.chunker import chunk_document
    try:
        from hermes_org.config import get_config
        config = get_config()
        chunk_size = config.get("rag.chunk_size", 512)
        chunk_overlap = config.get("rag.chunk_overlap", 50)
    except Exception:
        chunk_size = 512
        chunk_overlap = 50

    chunks = chunk_document(
        text=text, doc_name=file.filename, kb_name=kb_name,
        chunk_size=chunk_size, chunk_overlap=chunk_overlap,
    )

    if not chunks:
        raise HTTPException(status_code=400, detail="Document produced no chunks")

    store = _get_store()
    embed_fn = _get_embed_fn()
    if store is None or embed_fn is None:
        raise HTTPException(status_code=500, detail="RAG system not initialized")

    vectors = [embed_fn(c["content"]) for c in chunks]
    store.insert(chunks, vectors)

    logger.info("Uploaded %s to KB %s: %d chunks", file.filename, kb_name, len(chunks))

    # Return HTML for browser, JSON for API
    if request.headers.get("HX-Request") == "true":
        return HTMLResponse(f"""
        <div class="flash success">✅ 已上传 <strong>{file.filename}</strong> — {len(chunks)} 个片段</div>
        """)
    return {
        "doc_name": file.filename,
        "kb_name": kb_name,
        "chunk_count": len(chunks),
    }


@router.get("/documents")
async def list_documents(kb_name: str):
    """List all documents in a knowledge base."""
    store = _get_store()
    if store is None:
        return []
    return store.list_documents(kb_name)


@router.delete("/documents/{doc_name}")
async def delete_document(request: Request, kb_name: str, doc_name: str):
    """Delete a document and return updated doc list HTML fragment."""
    store = _get_store()
    if store is None:
        raise HTTPException(status_code=404, detail="Document not found")

    store.delete_by_document(doc_name)
    logger.info("Deleted document %s from KB %s", doc_name, kb_name)

    # Return HTML for browser, JSON for API
    if request.headers.get("HX-Request") == "true":
        templates = _get_templates()
        docs = store.list_documents(kb_name)
        html = templates.get_template("knowledge_docs.html").render(
            documents=docs, kb_name=kb_name
        )
        return HTMLResponse(html)
    return {"status": "deleted", "doc_name": doc_name, "kb_name": kb_name}


@router.post("/retrieve")
async def retrieve_from_kb(
    kb_name: str,
    request: Request,
    query: str = Form(None),
    top_k: int = Form(5),
):
    """Test retrieval from a knowledge base. Supports form and JSON."""
    # Support both form-encoded and JSON
    if query is None:
        try:
            body = await request.json()
            query = body.get("query", "").strip()
            top_k = body.get("top_k", 5)
        except Exception:
            raise HTTPException(status_code=400, detail="Query is required")

    query = (query or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query is required")

    top_k = min(int(top_k or 5), 10)

    store = _get_store()
    embed_fn = _get_embed_fn()
    if store is None or embed_fn is None:
        return {"total": 0, "chunks": []}

    query_vec = embed_fn(query)
    results = store.search(query_vec, top_k=top_k, kb_name=kb_name)

    # Return HTML fragment for browser/htmx
    if request.headers.get("HX-Request") == "true":
        if not results:
            return HTMLResponse(
                '<div class="flash info">未找到相关结果。</div>'
            )
        chunks_html = ""
        for r in results:
            chunks_html += f"""
        <div class="chunk">
            <div class="score">相关度: {r['score']:.4f} · 来源: {r['doc_name']}</div>
            <div style="margin-top:4px">{r['content'][:500]}</div>
        </div>"""
        return HTMLResponse(f"""
        <div class="flash success">找到 {len(results)} 个相关片段:</div>
        {chunks_html}
        """)

    # JSON API response
    return {
        "total": len(results),
        "chunks": [
            {
                "id": r["chunk_id"],
                "content": r["content"],
                "score": round(r["score"], 4),
                "doc_name": r["doc_name"],
            }
            for r in results
        ],
    }
