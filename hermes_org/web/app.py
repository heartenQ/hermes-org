"""Web management interface application.

FastAPI app for knowledge base management, document upload,
retrieval testing, and team administration.

Serves both API endpoints (/api/*) and HTML pages (Jinja2 templates).
"""

import logging

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pathlib import Path

logger = logging.getLogger(__name__)


def create_web_app(config) -> FastAPI:
    """Create and configure the FastAPI web application.

    Args:
        config: hermes_org Config instance.

    Returns:
        A configured FastAPI application.
    """
    app = FastAPI(
        title="Hermes-Org Management",
        description="Team knowledge base and administration interface",
        version="0.1.0",
    )

    # Store config in app state for routes
    app.state.config = config

    # Mount page routes (HTML templates) — must be before API routes
    from hermes_org.web.routes import pages
    app.include_router(pages.router)

    # Mount API routes
    from hermes_org.web.routes import knowledge, document, admin
    app.include_router(knowledge.router)
    app.include_router(document.router)
    app.include_router(admin.router)

    logger.info("Web app created with HTML pages and API routes")
    return app
