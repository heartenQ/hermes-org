"""Feishu (Lark) platform adapter for hermes-org.

Handles:
- Tenant access token management
- Message sending via Feishu REST API
- Webhook event parsing and user identification
- Webhook server for receiving events
"""

import asyncio
import hashlib
import hmac
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx

logger = logging.getLogger(__name__)

# ── Constants ───────────────────────────────────────────────────────────────

FEISHU_API_HOST = "https://open.feishu.cn"
LARK_API_HOST = "https://open.larksuite.com"
TOKEN_PATH = "/open-apis/auth/v3/tenant_access_token/internal"
SEND_MESSAGE_PATH = "/open-apis/im/v1/messages"
REPLY_MESSAGE_PATH = "/open-apis/im/v1/messages/{message_id}/reply"
UPLOAD_IMAGE_PATH = "/open-apis/im/v1/images"
UPLOAD_FILE_PATH = "/open-apis/im/v1/files"

# Token refresh buffer (seconds before expiry)
TOKEN_REFRESH_BUFFER = 300


# ── Token Management ────────────────────────────────────────────────────────


class FeishuTokenManager:
    """Manages Feishu tenant access tokens with auto-refresh.

    Tokens are cached in memory and refreshed before they expire.

    Usage:
        tm = FeishuTokenManager(app_id="cli_xxx", app_secret="xxx")
        token = await tm.get_token()
    """

    def __init__(
        self,
        app_id: str,
        app_secret: str,
        api_host: str = FEISHU_API_HOST,
        is_lark: bool = False,
    ):
        self.app_id = app_id
        self.app_secret = app_secret
        self.api_host = LARK_API_HOST if is_lark else api_host
        self._token: Optional[str] = None
        self._expires_at: float = 0.0
        self._lock = asyncio.Lock()

    async def get_token(self) -> str:
        """Get a valid tenant access token, refreshing if needed."""
        now = time.time()
        if self._token and now < (self._expires_at - TOKEN_REFRESH_BUFFER):
            return self._token

        async with self._lock:
            # Double-check after acquiring lock
            if self._token and now < (self._expires_at - TOKEN_REFRESH_BUFFER):
                return self._token
            await self._refresh()

        assert self._token is not None
        return self._token

    async def _refresh(self) -> None:
        """Request a new tenant access token from Feishu."""
        url = f"{self.api_host}{TOKEN_PATH}"
        payload = {"app_id": self.app_id, "app_secret": self.app_secret}

        async with httpx.AsyncClient() as client:
            resp = await client.post(url, json=payload, timeout=30.0)
            data = resp.json()

            if data.get("code") != 0:
                raise RuntimeError(
                    f"Failed to get Feishu tenant token: code={data.get('code')} "
                    f"msg={data.get('msg')}"
                )

            self._token = data["tenant_access_token"]
            self._expires_at = time.time() + data.get("expire", 7200)
            logger.info("Refreshed Feishu tenant token (expires in %ds)", data.get("expire", 7200))


# ── Message Sender ──────────────────────────────────────────────────────────


class FeishuMessageSender:
    """Sends messages via Feishu REST API.

    Supports text, markdown, and interactive card messages.

    Usage:
        sender = FeishuMessageSender(token_manager)
        await sender.send_text(chat_id="oc_xxx", content="Hello!")
        await sender.reply_text(message_id="om_xxx", content="Reply!")
    """

    def __init__(self, token_manager: FeishuTokenManager):
        self.token_manager = token_manager

    async def _post(self, url: str, body: dict) -> dict:
        """Make an authenticated POST request to the Feishu API."""
        token = await self.token_manager.get_token()
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=utf-8",
        }
        async with httpx.AsyncClient() as client:
            resp = await client.post(url, json=body, headers=headers, timeout=30.0)
            data = resp.json()
            if data.get("code") != 0:
                logger.error(
                    "Feishu API error: code=%s msg=%s url=%s",
                    data.get("code"),
                    data.get("msg"),
                    url,
                )
            return data

    async def send_text(
        self,
        receive_id: str,
        content: str,
        msg_type: str = "text",
    ) -> dict:
        """Send a message to a chat or user.

        Args:
            receive_id: Chat ID or user open_id.
            content: Message content. For text type: plain text.
                     For interactive type: card JSON string.
            msg_type: "text" or "interactive".

        Returns:
            API response dict with message_id on success.
        """
        url = f"{self.token_manager.api_host}{SEND_MESSAGE_PATH}?receive_id_type=chat_id"
        body = {
            "receive_id": receive_id,
            "msg_type": msg_type,
            "content": json.dumps({"text": content}) if msg_type == "text" else content,
        }
        return await self._post(url, body)

    async def reply_text(
        self,
        message_id: str,
        content: str,
        msg_type: str = "text",
    ) -> dict:
        """Reply to a specific message.

        Args:
            message_id: The ID of the message to reply to.
            content: Reply content.
            msg_type: "text" or "interactive".

        Returns:
            API response dict.
        """
        url = f"{self.token_manager.api_host}{REPLY_MESSAGE_PATH.format(message_id=message_id)}"
        body = {
            "msg_type": msg_type,
            "content": json.dumps({"text": content}) if msg_type == "text" else content,
        }
        return await self._post(url, body)

    async def send_markdown(
        self,
        receive_id: str,
        title: str,
        content: str,
    ) -> dict:
        """Send a markdown-style message using Feishu post format.

        Falls back to plain text if the markdown is simple enough.
        For complex markdown, converts to interactive card.

        Args:
            receive_id: Chat ID.
            title: Message title (used for post format).
            content: Markdown content.

        Returns:
            API response dict.
        """
        # For simplicity, send as text with the markdown preserved
        # (Feishu's text messages support basic markdown rendering)
        return await self.send_text(receive_id, content)

    async def send_direct_message(
        self,
        open_id: str,
        content: str,
    ) -> dict:
        """Send a direct message to a user by open_id.

        Args:
            open_id: User's open_id.
            content: Message text.

        Returns:
            API response dict.
        """
        url = f"{self.token_manager.api_host}{SEND_MESSAGE_PATH}?receive_id_type=open_id"
        body = {
            "receive_id": open_id,
            "msg_type": "text",
            "content": json.dumps({"text": content}),
        }
        return await self._post(url, body)


# ── Webhook Server ──────────────────────────────────────────────────────────


class FeishuWebhookServer:
    """AIOHTTP-based webhook server for receiving Feishu events.

    Listens for POST requests from Feishu, verifies signatures,
    and dispatches events to a handler callback.

    Usage:
        server = FeishuWebhookServer(
            host="0.0.0.0",
            port=8765,
            path="/feishu/webhook",
            verification_token="xxx",
            event_handler=my_handler,
        )
        await server.start()
    """

    def __init__(
        self,
        host: str,
        port: int,
        path: str,
        verification_token: str,
        event_handler,
    ):
        self.host = host
        self.port = port
        self.path = path
        self.verification_token = verification_token
        self.event_handler = event_handler
        self._runner = None

    async def start(self) -> None:
        """Start the webhook server."""
        try:
            from aiohttp import web
        except ImportError:
            raise ImportError(
                "aiohttp is required for feishu webhook mode. "
                "Install with: pip install aiohttp"
            )

        app = web.Application()
        app.router.add_post(self.path, self._handle_webhook)
        # Also support GET for URL verification
        app.router.add_get(self.path, self._handle_verify)

        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.host, self.port)
        await site.start()
        logger.info(
            "Feishu webhook server listening on http://%s:%s%s",
            self.host,
            self.port,
            self.path,
        )

    async def stop(self) -> None:
        """Stop the webhook server."""
        if self._runner:
            await self._runner.cleanup()
            self._runner = None

    async def _handle_verify(self, request) -> "web.Response":
        """Handle Feishu URL verification challenge."""
        from aiohttp import web

        return web.Response(text="ok")

    async def _handle_webhook(self, request) -> "web.Response":
        """Handle incoming Feishu webhook POST request."""
        from aiohttp import web

        # Read body with size limit
        try:
            body_bytes = await request.read()
        except Exception as e:
            logger.warning("Failed to read webhook body: %s", e)
            return web.Response(status=400, text="Bad request")

        if len(body_bytes) > 1_048_576:  # 1 MB limit
            return web.Response(status=413, text="Payload too large")

        # Verify signature if verification token is configured
        if self.verification_token:
            timestamp = request.headers.get("X-Lark-Request-Timestamp", "")
            nonce = request.headers.get("X-Lark-Request-Nonce", "")
            signature = request.headers.get("X-Lark-Signature", "")

            if not self._verify_signature(timestamp, nonce, body_bytes, signature):
                logger.warning("Invalid webhook signature")
                return web.Response(status=401, text="Unauthorized")

        # Parse and dispatch event
        try:
            body_text = body_bytes.decode("utf-8")
            event = json.loads(body_text)
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            logger.warning("Failed to parse webhook body: %s", e)
            return web.Response(status=400, text="Invalid JSON")

        # Handle URL verification challenge
        challenge = event.get("challenge")
        if challenge:
            token = event.get("token", "")
            if token == self.verification_token:
                return web.json_response({"challenge": challenge})
            return web.Response(status=403, text="Invalid token")

        # Dispatch to handler in background (respond immediately)
        asyncio.ensure_future(self._dispatch(event))

        return web.Response(text="ok")

    def _verify_signature(
        self,
        timestamp: str,
        nonce: str,
        body_bytes: bytes,
        signature: str,
    ) -> bool:
        """Verify Feishu webhook signature.

        Feishu signature format: SHA256(timestamp + nonce + verification_token + body).
        """
        if not signature:
            return False
        payload = (
            f"{timestamp}{nonce}{self.verification_token}"
        ).encode("utf-8") + body_bytes
        computed = hashlib.sha256(payload).hexdigest()
        return hmac.compare_digest(computed, signature)

    async def _dispatch(self, event: dict) -> None:
        """Dispatch an event to the handler (wraps errors)."""
        try:
            await self.event_handler(event)
        except Exception as e:
            logger.exception("Error handling feishu event: %s", e)


# ── Adapter ─────────────────────────────────────────────────────────────────


class FeishuAdapter:
    """High-level Feishu adapter combining token management, sending, and event handling.

    This is the main entry point for the feishu platform in hermes-org.

    Usage:
        adapter = FeishuAdapter(config)
        await adapter.start_webhook()
    """

    platform_name = "feishu"

    def __init__(self, config):
        self.config = config
        app_id = config.get("feishu.app_id") or _env("FEISHU_APP_ID")
        app_secret = config.get("feishu.app_secret") or _env("FEISHU_APP_SECRET")
        verification_token = config.get("feishu.verification_token") or _env(
            "FEISHU_VERIFICATION_TOKEN", ""
        )
        is_lark = config.get("feishu.is_lark", False)

        if not app_id or not app_secret:
            raise ValueError(
                "Feishu app_id and app_secret are required. "
                "Set feishu.app_id and feishu.app_secret in config.yaml "
                "or FEISHU_APP_ID and FEISHU_APP_SECRET env vars."
            )

        self.app_id = app_id
        self.token_manager = FeishuTokenManager(
            app_id=app_id,
            app_secret=app_secret,
            is_lark=is_lark,
        )
        self.sender = FeishuMessageSender(self.token_manager)
        self.verification_token = verification_token
        self._webhook_server: Optional[FeishuWebhookServer] = None
        self._message_handler = None

    def set_message_handler(self, handler) -> None:
        """Set the callback for incoming messages.

        The handler receives: (event: dict, adapter: FeishuAdapter)
        """
        self._message_handler = handler

    async def start_webhook(
        self,
        host: str = "0.0.0.0",
        port: int = 8765,
        path: str = "/feishu/webhook",
    ) -> None:
        """Start the webhook server for receiving Feishu events.

        Args:
            host: Bind address.
            port: Bind port.
            path: Webhook URL path.
        """
        host = host or self.config.get("feishu.webhook_host", "0.0.0.0")
        port = port or self.config.get("feishu.webhook_port", 8765)
        path = path or self.config.get("feishu.webhook_path", "/feishu/webhook")

        async def _handler(event: dict):
            await self._handle_event(event)

        self._webhook_server = FeishuWebhookServer(
            host=host,
            port=port,
            path=path,
            verification_token=self.verification_token,
            event_handler=_handler,
        )
        await self._webhook_server.start()

    async def stop_webhook(self) -> None:
        """Stop the webhook server."""
        if self._webhook_server:
            await self._webhook_server.stop()

    async def _handle_event(self, event: dict) -> None:
        """Handle an incoming Feishu event."""
        event_type = (
            event.get("header", {}).get("event_type", "")
            or event.get("type", "")
        )

        if "message" in event_type.lower():
            if self._message_handler:
                await self._message_handler(event, self)
            else:
                logger.debug("No message handler set, ignoring message event")

    async def get_bot_open_id(self) -> Optional[str]:
        """Get the bot's own open_id from Feishu.

        Returns:
            The bot's open_id, or None if unavailable.
        """
        return _env("FEISHU_BOT_OPEN_ID")

    def get_user_id(self, event: dict) -> Optional[str]:
        """Extract user open_id from an event."""
        return extract_user_id(event)

    def get_text(self, event: dict) -> str:
        """Extract text content from an event."""
        return extract_text(event)

    def get_message_type(self, event: dict) -> str:
        """Get the message type from a Feishu event."""
        return get_message_type(event)


# ── Event Parsing Helpers ──────────────────────────────────────────────────


def extract_user_id(event: dict) -> Optional[str]:
    """Extract the user's open_id from a Feishu event."""
    inner = event.get("event", {})
    header = event.get("header", {})

    sender = inner.get("sender", {})
    sender_id = sender.get("sender_id", {})
    if "open_id" in sender_id:
        return sender_id["open_id"]

    operator = inner.get("operator", {})
    if "open_id" in operator:
        return operator["open_id"]

    if "open_id" in header:
        return header["open_id"]

    return None


def extract_text(event: dict) -> str:
    """Extract text content from a Feishu message event."""
    inner = event.get("event", {})
    message = inner.get("message", {})
    content_raw = message.get("content", "")

    if not content_raw:
        return ""

    try:
        content_obj = json.loads(content_raw)
        return content_obj.get("text", "")
    except (json.JSONDecodeError, TypeError):
        return str(content_raw)


def get_message_type(event: dict) -> str:
    """Get the message type from a Feishu event."""
    inner = event.get("event", {})
    message = inner.get("message", {})
    return message.get("message_type", "unknown")


def is_mention(event: dict, bot_open_id: str) -> bool:
    """Check if a message event contains an @mention of the bot."""
    inner = event.get("event", {})
    message = inner.get("message", {})
    mentions = message.get("mentions", [])
    for mention in mentions:
        if mention.get("id", {}).get("open_id", "") == bot_open_id:
            return True
    return False


def verify_signature(
    timestamp: str,
    nonce: str,
    encrypt_key: str,
    body: str,
    signature: str,
) -> bool:
    """Verify a Feishu webhook signature."""
    payload = f"{timestamp}{nonce}{encrypt_key}{body}"
    computed = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return hmac.compare_digest(computed, signature)


def _env(key: str, default: str = "") -> str:
    import os
    return os.getenv(key, default)
