"""Session manager — high-level wrapper around MemoryStore for session operations.

Provides convenience methods for managing conversation sessions:
- Active session tracking
- Context assembly for AIAgent
- FTS5 search across sessions
"""

import logging
from typing import Optional

from hermes_org.memory.store import MemoryStore

logger = logging.getLogger(__name__)


class SessionManager:
    """High-level session management for a single user.

    Wraps MemoryStore to provide convenience methods for the agent loop:
    tracking the active session, assembling context, and searching history.

    Usage:
        from hermes_org.config import get_config
        config = get_config()
        mgr = SessionManager(config, "ou_user_001")
        mgr.start_session(model="gpt-4o")
        mgr.add_user_message("Hello!")
        mgr.add_assistant_message("Hi there!")
        context = mgr.get_context()
    """

    def __init__(self, config, user_id: str):
        self.config = config
        self.user_id = user_id
        self.store = MemoryStore(config, user_id)
        self._active_session_id: Optional[str] = None

    @property
    def active_session_id(self) -> Optional[str]:
        return self._active_session_id

    def start_session(self, model: str = "", metadata: dict | None = None) -> str:
        """Start a new session and set it as active.

        Args:
            model: LLM model being used.
            metadata: Optional session metadata.

        Returns:
            The new session ID.
        """
        self._active_session_id = self.store.create_session(
            model=model, metadata=metadata
        )
        logger.info(
            "Started session %s for user %s", self._active_session_id, self.user_id
        )
        return self._active_session_id

    def resume_session(self, session_id: str) -> bool:
        """Resume an existing session.

        Returns True if the session exists and was resumed, False otherwise.
        """
        session = self.store.get_session(session_id)
        if session is None:
            logger.warning("Session %s not found for user %s", session_id, self.user_id)
            return False
        self._active_session_id = session_id
        self.store.touch_session(session_id)
        return True

    def add_user_message(self, content: str) -> int:
        """Add a user message to the active session."""
        if not self._active_session_id:
            self.start_session()
        return self.store.append_message(self._active_session_id, "user", content)

    def add_assistant_message(self, content: str, tool_calls: list[dict] | None = None) -> int:
        """Add an assistant message to the active session."""
        if not self._active_session_id:
            self.start_session()
        return self.store.append_message(
            self._active_session_id, "assistant", content, tool_calls=tool_calls
        )

    def add_system_message(self, content: str) -> int:
        """Add a system message to the active session."""
        if not self._active_session_id:
            self.start_session()
        return self.store.append_message(self._active_session_id, "system", content)

    def add_tool_result(self, content: str) -> int:
        """Add a tool result message to the active session."""
        if not self._active_session_id:
            self.start_session()
        return self.store.append_message(self._active_session_id, "tool", content)

    def get_context(self, limit: int = 50) -> list[dict]:
        """Get recent messages from the active session for agent context.

        Args:
            limit: Max number of recent messages to include.

        Returns:
            List of message dicts with role and content.
        """
        if not self._active_session_id:
            return []
        messages = self.store.get_messages(self._active_session_id, limit=limit)
        # Return only the fields the agent needs
        return [
            {
                "role": m["role"],
                "content": m["content"],
                "tool_calls": m.get("tool_calls"),
            }
            for m in messages
        ]

    def search_history(self, query: str, limit: int = 10) -> list[dict]:
        """Search all of this user's conversation history.

        Args:
            query: Search query.
            limit: Max results.

        Returns:
            List of matched message dicts.
        """
        return self.store.search_messages(query, limit=limit)

    def list_recent_sessions(self, limit: int = 10) -> list[dict]:
        """List recently active sessions."""
        return self.store.list_sessions(limit=limit)

    def get_memory_context(self, limit: int = 20) -> list[dict]:
        """Get persistent memories for context assembly.

        Returns the most important memories across all categories.
        """
        return self.store.get_memories(limit=limit)
