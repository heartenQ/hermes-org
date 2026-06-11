"""Feishu-only gateway application for hermes-org.

Integrates hermes AIAgent with:
- Per-user memory isolation (MemoryStore + SessionManager)
- Three-layer skills (SkillLoader)
- Embedded RAG (ragflow_retrieve tool)
- Feishu messaging (FeishuAdapter)

Message flow:
  Feishu webhook event
    → extract user_id + text
    → create/configure AIAgent for user
    → run agent with user context
    → send reply back via Feishu
"""

import asyncio
import logging
import os
import re
from typing import Optional

logger = logging.getLogger(__name__)


# ── Gateway App ─────────────────────────────────────────────────────────────


class OrgGateway:
    """Hermes-Org gateway: connects Feishu events to the AIAgent.

    Manages per-user agent instances with memory isolation,
    skill loading, and RAG integration.

    Usage:
        from hermes_org.config import get_config
        config = get_config()
        gw = OrgGateway(config)
        await gw.start()
    """

    def __init__(self, config):
        self.config = config
        self._adapter = None
        self._agent_cache: dict[str, dict] = {}  # user_id → {agent, mgr, last_used}
        self._agent_cache_max_size = 64

    async def start(self) -> None:
        """Start the gateway: initialize feishu adapter and begin listening."""
        from hermes_org.gateway.feishu import FeishuAdapter

        # Register the RAG tool with hermes tool registry
        self._register_tools()

        self._adapter = FeishuAdapter(self.config)
        self._adapter.set_message_handler(self._on_message)

        logger.info("Starting Feishu webhook server...")
        await self._adapter.start_webhook()
        logger.info("Feishu gateway is ready")

        # Keep running (wait on an event that never fires)
        await asyncio.Event().wait()

    def _register_tools(self) -> None:
        """Register hermes-org tools with the hermes tool registry."""
        try:
            from hermes_org.rag.tool import register_tool as register_rag
            register_rag()
            logger.info("Registered ragflow_retrieve tool")
        except Exception as e:
            logger.warning("Failed to register RAG tool: %s", e)

        try:
            from hermes_org.tools.team_tools import register_team_tools
            register_team_tools()
            logger.info("Registered team tools")
        except Exception as e:
            logger.warning("Failed to register team tools: %s", e)

    async def stop(self) -> None:
        """Stop the gateway."""
        if self._adapter:
            await self._adapter.stop_webhook()
        logger.info("Feishu gateway stopped")

    async def _on_message(self, event: dict, adapter) -> None:
        """Handle an incoming Feishu message event.

        This is the main message processing entry point.
        """
        user_id = adapter.get_user_id(event)
        if not user_id:
            logger.warning("Could not extract user_id from event, ignoring")
            return

        text = adapter.get_text(event)
        if not text or not text.strip():
            logger.debug("Empty text message from user %s, ignoring", user_id)
            return

        msg_type = adapter.get_message_type(event)
        if msg_type == "file":
            await self._handle_file_ingestion(event, adapter, user_id)
            return
        elif msg_type == "image":
            await self._send_reply(
                event, adapter, user_id,
                "📷 收到图片。如需提取图中文字作为知识，请使用 /learn 命令粘贴文字内容。",
            )
            return
        elif msg_type != "text":
            logger.debug("Non-text message type '%s' from user %s", msg_type, user_id)
            await self._send_reply(
                event, adapter, user_id,
                f"不支持的消息类型: {msg_type}。请发送文字消息或文件。",
            )
            return

        # Check if this is a slash command
        cmd = _parse_command(text)

        logger.info(
            "Processing message from user=%s cmd=%s text_len=%d",
            user_id, cmd, len(text),
        )

        try:
            await self._process_message(event, adapter, user_id, text, cmd)
        except Exception as e:
            logger.exception("Error processing message from user %s: %s", user_id, e)
            try:
                await self._send_reply(
                    event, adapter, user_id,
                    f"❌ 处理消息时出错: {e}",
                )
            except Exception:
                pass

    async def _process_message(
        self,
        event: dict,
        adapter,
        user_id: str,
        text: str,
        cmd: Optional[str],
    ) -> None:
        """Process a text message through the AIAgent pipeline."""
        chat_id = _extract_chat_id(event)

        # Handle special commands
        if cmd:
            response = await self._handle_command(user_id, cmd, text)
            if response:
                await self._send_reply(event, adapter, user_id, response)
                return

        # Send typing indicator
        await self._send_typing(event, adapter)

        # Build agent context with memory and skills
        context = self._build_user_context(user_id)

        # Run the agent
        response = await self._run_agent(user_id, text, context)

        # Send response
        if response:
            await self._send_reply(event, adapter, user_id, response)

    async def _run_agent(
        self,
        user_id: str,
        prompt: str,
        context: dict,
    ) -> str:
        """Run the AIAgent with the user's message and context.

        Creates or reuses an AIAgent instance for this user,
        configured with their memory, skills, and the RAG tool.

        Args:
            user_id: Feishu open_id.
            prompt: The user's message text.
            context: Pre-built context dict with memories and skills info.

        Returns:
            The agent's text response.
        """
        try:
            from run_agent import AIAgent
        except ImportError:
            logger.error("hermes-agent run_agent module not available")
            return "❌ Agent 核心模块未安装，请联系管理员。"

        # Resolve LLM configuration
        base_url = _env("LLM_BASE_URL", "")
        api_key = _env("LLM_API_KEY") or _env("OPENROUTER_API_KEY") or _env("OPENAI_API_KEY")
        model = _env("LLM_MODEL", "")
        provider = _env("LLM_PROVIDER", "")

        if not api_key:
            return "❌ 未配置 LLM API Key，请设置环境变量。"

        # Build system prompt with user context
        system_prompt = self._build_system_prompt(user_id, context)

        # Gather enabled tools (from config + RAG)
        enabled_toolsets = self._get_enabled_toolsets()

        # Run the agent synchronously in a thread pool
        loop = asyncio.get_event_loop()

        def _run():
            agent = AIAgent(
                base_url=base_url or None,
                api_key=api_key,
                provider=provider or None,
                model=model or "",
                max_iterations=30,
                quiet_mode=True,
                verbose_logging=False,
                enabled_toolsets=enabled_toolsets,
                ephemeral_system_prompt=system_prompt,
                user_id=user_id,
                platform="feishu",
                skip_context_files=True,
                skip_memory=True,  # We handle memory ourselves
            )
            return agent.run_conversation(prompt)

        try:
            result = await loop.run_in_executor(None, _run)
            if isinstance(result, str):
                return result
            return str(result)
        except Exception as e:
            logger.error("Agent run failed for user %s: %s", user_id, e)
            return f"❌ Agent 运行出错: {e}"

    def _build_user_context(self, user_id: str) -> dict:
        """Build context dict for a user from memory, skills, and RAG.

        Returns a dict with recent conversation, memories, and skill info.
        """
        context = {
            "user_id": user_id,
            "recent_messages": [],
            "memories": [],
            "skills": {},
        }

        try:
            from hermes_org.memory.session import SessionManager

            mgr = SessionManager(self.config, user_id)
            context["recent_messages"] = mgr.get_context(limit=20)
            context["memories"] = mgr.get_memory_context(limit=10)
            context["_session_mgr"] = mgr
        except Exception as e:
            logger.debug("Memory context unavailable for %s: %s", user_id, e)

        try:
            from hermes_org.skills.loader import SkillLoader

            loader = SkillLoader(self.config)
            context["skills"] = loader.load_skills(user_id)
        except Exception as e:
            logger.debug("Skills unavailable for %s: %s", user_id, e)

        return context

    def _build_system_prompt(self, user_id: str, context: dict) -> str:
        """Build a system prompt incorporating user memories and skills."""
        parts = ["你是 Hermes-Org，一个团队 AI 助手。"]

        # Add user memories
        memories = context.get("memories", [])
        if memories:
            parts.append("\n## 用户偏好与记忆")
            for mem in memories[:5]:
                parts.append(f"- [{mem.get('category', '')}] {mem.get('content', '')}")

        # Add available skills
        skills = context.get("skills", {})
        if skills:
            parts.append("\n## 可用技能")
            for name, skill in list(skills.items())[:10]:
                parts.append(f"- **{name}**: {skill.description}")

        # Add RAG knowledge base hint
        try:
            from hermes_org.rag.tool import _get_store
            store = _get_store()
            if store and store.count() > 0:
                kbs = store.list_knowledge_bases()
                parts.append(
                    f"\n## 团队知识库\n"
                    f"团队知识库中有 {store.count()} 个文档片段"
                    f"（{', '.join(kbs[:5])}）。\n"
                    f"当需要团队相关知识时，使用 ragflow_retrieve 工具搜索。"
                )
        except Exception:
            pass

        # Add conversation history
        recent = context.get("recent_messages", [])
        if recent:
            parts.append("\n## 最近对话")
            for msg in recent[-6:]:
                role = "用户" if msg["role"] == "user" else "助手"
                content = str(msg.get("content", ""))[:200]
                parts.append(f"- {role}: {content}")

        parts.append(
            "\n用中文回复。保持简洁、有帮助。"
            "如果需要团队特定知识，使用 ragflow_retrieve 工具。"
        )

        return "\n".join(parts)

    def _get_enabled_toolsets(self) -> list[str]:
        """Get the list of enabled toolsets from config."""
        from hermes_org.config import get_config

        config = get_config()
        # Start with core tools
        toolsets = ["core"]

        # Add RAG tool if available
        try:
            from hermes_org.rag.tool import ragflow_retrieve
            toolsets.append("ragflow_retrieve")
        except Exception:
            pass

        return toolsets

    async def _handle_command(
        self, user_id: str, cmd: str, text: str
    ) -> Optional[str]:
        """Handle slash commands. Returns response text or None if not handled."""
        cmd = cmd.lower()

        if cmd == "help":
            return (
                "**Hermes-Org 指令帮助**\n\n"
                "/help — 显示此帮助\n"
                "/new — 开始新对话\n"
                "/skills — 列出可用技能\n"
                "/memory — 显示我的记忆\n"
                "/kb — 查看知识库状态\n"
                "/model — 显示当前模型"
            )

        if cmd == "new":
            try:
                from hermes_org.memory.session import SessionManager
                mgr = SessionManager(self.config, user_id)
                mgr.start_session()
                return "✅ 已开始新对话。"
            except Exception:
                return "✅ 已重置对话。"

        if cmd == "skills":
            try:
                from hermes_org.skills.loader import SkillLoader
                loader = SkillLoader(self.config)
                skills = loader.load_skills(user_id)
                if not skills:
                    return "📋 暂无可用技能。"
                lines = ["**可用技能:**"]
                for name, skill in skills.items():
                    lines.append(f"- **{name}**: {skill.description}")
                return "\n".join(lines)
            except Exception as e:
                return f"❌ 加载技能失败: {e}"

        if cmd == "memory":
            try:
                from hermes_org.memory.session import SessionManager
                mgr = SessionManager(self.config, user_id)
                memories = mgr.get_memory_context(limit=10)
                if not memories:
                    return "📝 暂无记忆。"
                lines = ["**我的记忆:**"]
                for mem in memories:
                    lines.append(
                        f"- [{mem.get('category', '')}] "
                        f"{mem.get('content', '')[:100]}"
                    )
                return "\n".join(lines)
            except Exception as e:
                return f"❌ 加载记忆失败: {e}"

        if cmd == "kb":
            try:
                from hermes_org.rag.tool import _get_store
                store = _get_store()
                if store is None:
                    return "📚 知识库未初始化。"
                total = store.count()
                kbs = store.list_knowledge_bases()
                if not kbs:
                    return "📚 知识库为空。通过 Web 管理界面上传文档。"
                lines = [f"**知识库状态** — {total} 个片段"]
                for kb in kbs:
                    lines.append(f"- {kb}: {store.count(kb)} 片段")
                return "\n".join(lines)
            except Exception as e:
                return f"❌ 获取知识库状态失败: {e}"

        if cmd == "model":
            model = _env("LLM_MODEL", "未配置")
            provider = _env("LLM_PROVIDER", "未配置")
            return f"🤖 当前模型: **{provider}/{model}**"

        if cmd == "learn":
            return await self._handle_learn_command(user_id, text)

        return None

    async def _handle_learn_command(self, user_id: str, text: str) -> str:
        """Handle /learn command: ingest knowledge into RAG.

        Usage:
            /learn <kb_name> <knowledge content>
            /learn default The deployment process uses Docker Compose.
        """
        parts = text.split(maxsplit=1)
        if len(parts) < 2 or not parts[1].strip():
            return (
                "📚 **知识摄入命令**\n\n"
                "用法: `/learn <知识库名> <知识内容>`\n\n"
                "示例:\n"
                "- `/learn default 部署流程使用 Docker Compose。`\n"
                "- `/learn team_api API 鉴权使用 JWT token。`\n\n"
                "也可以直接发送文件（.txt/.md/.csv/.json/.yaml），"
                "文件内容会自动摄入到 default 知识库。"
            )

        args = parts[1].strip().split(maxsplit=1)
        if len(args) < 2:
            return (
                "❌ 格式错误。用法: `/learn <知识库名> <知识内容>`\n"
                "例如: `/learn default 部署流程使用 Docker Compose。`"
            )

        kb_name = args[0].strip()
        content = args[1].strip()

        if not content:
            return "❌ 知识内容不能为空。"

        return await self._ingest_text(user_id, kb_name, "manual_input", content)

    async def _handle_file_ingestion(
        self, event: dict, adapter, user_id: str
    ) -> None:
        """Handle file message: download and ingest into RAG."""
        file_key = _extract_file_key(event)
        file_name = _extract_file_name(event)

        if not file_key:
            await self._send_reply(event, adapter, user_id, "❌ 无法获取文件信息。")
            return

        if not file_name:
            file_name = "unknown_file.txt"

        # Check supported extension
        ext = "." + file_name.rsplit(".", 1)[-1].lower() if "." in file_name else ""
        supported = {".txt", ".md", ".csv", ".json", ".yaml", ".yml"}
        if ext not in supported:
            await self._send_reply(
                event, adapter, user_id,
                f"❌ 不支持的文件类型: {ext}。支持: {', '.join(sorted(supported))}",
            )
            return

        await self._send_reply(event, adapter, user_id, f"📄 正在处理 `{file_name}` ...")

        try:
            # Download file content via Feishu API
            token = await adapter.token_manager.get_token()
            content_text = await self._download_file_content(
                adapter.token_manager.api_host, token, file_key,
            )

            if not content_text:
                await self._send_reply(
                    event, adapter, user_id,
                    "❌ 文件内容为空或无法解析。",
                )
                return

            # Ingest
            result = await self._ingest_text(
                user_id, "default", file_name, content_text,
            )
            await self._send_reply(event, adapter, user_id, result)

        except Exception as e:
            logger.exception("File ingestion failed: %s", e)
            await self._send_reply(
                event, adapter, user_id,
                f"❌ 文件处理失败: {e}",
            )

    async def _ingest_text(
        self, user_id: str, kb_name: str, source: str, text: str,
    ) -> str:
        """Ingest text content into the RAG knowledge base.

        Args:
            user_id: User performing the ingestion.
            kb_name: Target knowledge base name.
            source: Source identifier (filename or 'manual_input').
            text: The text content to ingest.

        Returns:
            Result message string.
        """
        try:
            from hermes_org.rag.chunker import chunk_document

            chunk_size = self.config.get("rag.chunk_size", 512)
            chunk_overlap = self.config.get("rag.chunk_overlap", 50)

            chunks = chunk_document(
                text=text,
                doc_name=source,
                kb_name=kb_name,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

            if not chunks:
                return "❌ 文本无法生成有效片段。"

            from hermes_org.rag.tool import _get_store, _get_embed_fn

            store = _get_store()
            embed_fn = _get_embed_fn()

            if store is None or embed_fn is None:
                return "❌ RAG 系统未初始化。"

            vectors = [embed_fn(c["content"]) for c in chunks]
            store.insert(chunks, vectors)

            logger.info(
                "User %s ingested %d chunks into KB '%s' from %s",
                user_id, len(chunks), kb_name, source,
            )

            return (
                f"✅ 知识已摄入!\n"
                f"知识库: **{kb_name}**\n"
                f"来源: {source}\n"
                f"片段数: {len(chunks)}\n"
                f"之后对话中可以使用 `ragflow_retrieve` 工具检索这些知识。"
            )
        except Exception as e:
            logger.exception("Text ingestion failed: %s", e)
            return f"❌ 知识摄入失败: {e}"

    async def _download_file_content(
        self, api_host: str, token: str, file_key: str,
    ) -> str:
        """Download file content from Feishu.

        Uses the Feishu message resource API to get file content.

        Args:
            api_host: Feishu API host.
            token: Tenant access token.
            file_key: File key from the message.

        Returns:
            Decoded file text content.
        """
        import httpx

        url = f"{api_host}/open-apis/im/v1/messages/{file_key}/resources/{file_key}"
        headers = {"Authorization": f"Bearer {token}"}

        async with httpx.AsyncClient() as client:
            resp = await client.get(
                url, headers=headers, follow_redirects=True, timeout=30.0,
            )
            if resp.status_code != 200:
                logger.error(
                    "Failed to download file: status=%s", resp.status_code,
                )
                return ""

            content_type = resp.headers.get("content-type", "")
            if "json" in content_type:
                data = resp.json()
                if data.get("code") != 0:
                    logger.error(
                        "Feishu API error downloading file: code=%s msg=%s",
                        data.get("code"), data.get("msg"),
                    )
                    return ""
                # File content may be in data.content
                return data.get("content", "")

            # Raw file content
            try:
                return resp.text
            except Exception:
                try:
                    return resp.content.decode("utf-8")
                except Exception:
                    return ""

    async def _send_reply(
        self,
        event: dict,
        adapter,
        user_id: str,
        text: str,
    ) -> None:
        """Send a reply message back to the user via Feishu."""
        if not text:
            return

        try:
            msg_id = _extract_message_id(event)
            chat_id = _extract_chat_id(event)

            # Truncate long messages
            if len(text) > 10000:
                text = text[:9900] + "\n\n... [消息已截断]"

            if msg_id:
                result = await adapter.sender.reply_text(msg_id, text)
            elif chat_id:
                result = await adapter.sender.send_text(chat_id, text)
            else:
                result = await adapter.sender.send_direct_message(user_id, text)

            if result.get("code") != 0:
                logger.error(
                    "Failed to send reply to %s: code=%s msg=%s",
                    user_id,
                    result.get("code"),
                    result.get("msg"),
                )
        except Exception as e:
            logger.exception("Failed to send reply to %s: %s", user_id, e)

    async def _send_typing(self, event: dict, adapter) -> None:
        """Send a typing indicator (placeholder — feishu doesn't support typing natively).
        We could send a "processing..." reply as a temporary message.
        """
        pass


# ── Helpers ─────────────────────────────────────────────────────────────────


def _parse_command(text: str) -> Optional[str]:
    """Extract slash command from text. Returns command name or None.

    A command is a single word starting with /.
    /help → help
    /kb test → kb
    /in valid → None (command name contains a space)
    """
    text = text.strip()
    if text.startswith("/"):
        # Split into words
        words = text.split(maxsplit=1)
        cmd = words[0][1:]  # Remove leading /
        # Command must be purely alphanumeric + underscore
        if re.match(r"^[a-zA-Z0-9_]+$", cmd):
            return cmd
    return None


def _extract_chat_id(event: dict) -> Optional[str]:
    """Extract chat_id from a Feishu event."""
    inner = event.get("event", {})
    msg = inner.get("message", {})
    return msg.get("chat_id")


def _extract_message_id(event: dict) -> Optional[str]:
    """Extract message_id from a Feishu event."""
    inner = event.get("event", {})
    msg = inner.get("message", {})
    return msg.get("message_id")


def _extract_file_key(event: dict) -> Optional[str]:
    """Extract file_key from a Feishu file message event."""
    import json
    inner = event.get("event", {})
    msg = inner.get("message", {})
    content_raw = msg.get("content", "")
    if not content_raw:
        return None
    try:
        content_obj = json.loads(content_raw)
        return content_obj.get("file_key")
    except (json.JSONDecodeError, TypeError):
        return None


def _extract_file_name(event: dict) -> Optional[str]:
    """Extract file_name from a Feishu file message event."""
    import json
    inner = event.get("event", {})
    msg = inner.get("message", {})
    content_raw = msg.get("content", "")
    if not content_raw:
        return None
    try:
        content_obj = json.loads(content_raw)
        return content_obj.get("file_name")
    except (json.JSONDecodeError, TypeError):
        return None


def _env(key: str, default: str = "") -> str:
    return os.getenv(key, default)


# ── Standalone Functions ────────────────────────────────────────────────────


async def create_gateway_app(config) -> OrgGateway:
    """Create and return the gateway application.

    Args:
        config: hermes_org Config instance.

    Returns:
        An OrgGateway instance.
    """
    gateway = OrgGateway(config)
    logger.info("Created OrgGateway (feishu-only)")
    return gateway
