"""Unified server entry point for hermes-org.

Starts both the Feishu gateway and the Web management interface
in a single process.
"""

import asyncio
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


def setup_logging(level: int = logging.INFO) -> None:
    """Configure logging for hermes-org."""
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(
        level=level,
        format=fmt,
        stream=sys.stderr,
    )


async def start_gateway(config) -> asyncio.Task:
    """Start the Feishu gateway. Returns the running task."""
    from hermes_org.gateway.app import create_gateway_app

    logger.info("Starting Feishu gateway...")
    gw = await create_gateway_app(config)
    gateway_task = asyncio.create_task(
        gw.start(),
        name="feishu-gateway",
    )
    return gateway_task


async def start_web(config) -> asyncio.Task:
    """Start the Web management interface. Returns the running task."""
    from hermes_org.web.app import create_web_app

    port = config.get("web.port", 8080)
    logger.info("Starting Web management interface on port %s...", port)

    web_app = create_web_app(config)
    import uvicorn

    web_config = uvicorn.Config(
        web_app,
        host="0.0.0.0",
        port=port,
        log_level="info",
    )
    server = uvicorn.Server(web_config)
    web_task = asyncio.create_task(
        server.serve(),
        name="web-interface",
    )
    return web_task


async def run_server(config) -> None:
    """Run both gateway and web server concurrently."""
    gateway_task = None
    web_task = None

    try:
        gateway_task = await start_gateway(config)
        web_task = await start_web(config)

        logger.info("Hermes-Org server is running (Feishu + Web UI)")

        # Wait for both tasks (they run indefinitely)
        done, pending = await asyncio.wait(
            [gateway_task, web_task],
            return_when=asyncio.FIRST_COMPLETED,
        )

        # If one exits, cancel the other
        for task in pending:
            task.cancel()

        # Check for exceptions
        for task in done:
            exc = task.exception()
            if exc:
                logger.error("Task failed: %s", exc)
                raise exc

    except asyncio.CancelledError:
        logger.info("Server shutdown requested")
    finally:
        if gateway_task and not gateway_task.done():
            gateway_task.cancel()
        if web_task and not web_task.done():
            web_task.cancel()
        logger.info("Server stopped")


def main() -> None:
    """Main entry point: parse config, set up logging, run server."""
    from hermes_org.config import get_config

    setup_logging()
    config = get_config()

    logger.info(
        "Hermes-Org v%s starting...",
        __import__("hermes_org").__version__,
    )

    try:
        asyncio.run(run_server(config))
    except KeyboardInterrupt:
        logger.info("Server interrupted by user")
    except Exception:
        logger.exception("Server failed to start")
        sys.exit(1)


if __name__ == "__main__":
    main()
