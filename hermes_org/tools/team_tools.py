"""Team-specific tools for hermes-org.

These tools complement the hermes built-in tools and the ragflow_retrieve
RAG tool. They provide team-oriented functionality like listing members,
checking team knowledge status, etc.

Register with the hermes tool registry via:
    from hermes_org.tools.team_tools import register_team_tools
    register_team_tools()
"""

import logging

logger = logging.getLogger(__name__)

# Tool schemas
TEAM_KB_STATUS_SCHEMA = {
    "name": "team_kb_status",
    "description": "查看团队知识库状态：列出所有知识库及其文档片段数量。",
    "parameters": {
        "type": "object",
        "properties": {},
        "required": [],
    },
}

TEAM_MEMBERS_SCHEMA = {
    "name": "team_members",
    "description": "查看团队成员列表（当前通过飞书接入的用户）。",
    "parameters": {
        "type": "object",
        "properties": {},
        "required": [],
    },
}


def team_kb_status() -> dict:
    """Return team knowledge base status.

    Returns:
        Dict with knowledge_bases list and total_chunks count.
    """
    try:
        from hermes_org.rag.tool import _get_store

        store = _get_store()
        if store is None:
            return {"knowledge_bases": [], "total_chunks": 0}

        kbs = []
        for kb_name in store.list_knowledge_bases():
            kbs.append({
                "name": kb_name,
                "chunk_count": store.count(kb_name),
            })

        return {
            "knowledge_bases": kbs,
            "total_chunks": store.count(),
        }
    except Exception as e:
        logger.error("team_kb_status failed: %s", e)
        return {"knowledge_bases": [], "total_chunks": 0, "error": str(e)}


def team_members() -> dict:
    """Return team members list.

    Currently returns users who have active memory stores.

    Returns:
        Dict with members list.
    """
    try:
        from hermes_org.config import get_config
        from pathlib import Path

        config = get_config()
        users_dir = config.users_dir

        if not users_dir.exists():
            return {"members": []}

        members = []
        for user_path in sorted(users_dir.iterdir()):
            if user_path.is_dir():
                memory_db = user_path / "memory.db"
                members.append({
                    "open_id": user_path.name,
                    "has_memory": memory_db.exists(),
                })

        return {"members": members}
    except Exception as e:
        logger.error("team_members failed: %s", e)
        return {"members": [], "error": str(e)}


def register_team_tools() -> bool:
    """Register team tools with the hermes tool registry.

    Returns True if registration succeeded.
    """
    try:
        from tools.registry import registry

        registry.register(
            name="team_kb_status",
            toolset="team",
            schema=TEAM_KB_STATUS_SCHEMA,
            handler=team_kb_status,
            description=TEAM_KB_STATUS_SCHEMA["description"],
            emoji="📚",
        )

        registry.register(
            name="team_members",
            toolset="team",
            schema=TEAM_MEMBERS_SCHEMA,
            handler=team_members,
            description=TEAM_MEMBERS_SCHEMA["description"],
            emoji="👥",
        )

        logger.info("Registered team tools (team_kb_status, team_members)")
        return True
    except ImportError:
        logger.warning("hermes tool registry not available, team tools not registered")
        return False
    except Exception as e:
        logger.error("Failed to register team tools: %s", e)
        return False
