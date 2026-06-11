"""Per-user SQLite memory storage with FTS5 full-text search.

Each user gets an independent SQLite database file at
data/users/{open_id}/memory.db. This ensures complete data isolation
between team members.
"""

import json
import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    """Return current UTC timestamp as ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _dict_factory(cursor, row) -> dict:
    """Row factory that returns dicts instead of tuples."""
    return {col[0]: row[idx] for idx, col in enumerate(cursor.description)}


class MemoryStore:
    """Per-user SQLite-backed memory store.

    Each instance is bound to a specific user's database file.
    All operations are scoped to that user.

    Usage:
        from hermes_org.config import get_config
        config = get_config()
        store = MemoryStore(config, "ou_user_001")
        sid = store.create_session()
        store.append_message(sid, "user", "Hello!")
    """

    def __init__(self, config, user_id: str):
        """
        Args:
            config: hermes_org Config instance.
            user_id: Feishu open_id of the user.
        """
        self.user_id = user_id
        self.db_path = config.user_memory_path(user_id)
        self._ensure_dir()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
        )
        self._conn.row_factory = _dict_factory
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._create_tables()

    def _ensure_dir(self) -> None:
        """Ensure the parent directory for the database exists."""
        parent = self.db_path.parent
        parent.mkdir(parents=True, exist_ok=True)

    def _create_tables(self) -> None:
        """Create tables and indexes if they don't exist."""
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                model TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                metadata TEXT DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                tool_calls TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT,
                content TEXT NOT NULL,
                importance REAL DEFAULT 0.5,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
                content,
                content_rowid='id',
                tokenize='unicode61'
            );

            CREATE INDEX IF NOT EXISTS idx_messages_session
                ON messages(session_id);
            CREATE INDEX IF NOT EXISTS idx_memories_category
                ON memories(category);
            """
        )

    def list_tables(self) -> list[str]:
        """Return names of all tables in the database."""
        rows = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
        return [r["name"] for r in rows]

    # ── Session Management ──────────────────────────────────────────────

    def create_session(self, model: str = "", metadata: dict | None = None) -> str:
        """Create a new session and return its ID.

        Args:
            model: Name of the LLM model being used.
            metadata: Optional dict of session metadata.

        Returns:
            A unique session ID string.
        """
        session_id = str(uuid.uuid4())
        now = _now_iso()
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)
        self._conn.execute(
            """INSERT INTO sessions (id, user_id, model, created_at, updated_at, metadata)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (session_id, self.user_id, model, now, now, meta_json),
        )
        self._conn.commit()
        logger.debug("Created session %s for user %s", session_id, self.user_id)
        return session_id

    def get_session(self, session_id: str) -> dict | None:
        """Get a session by ID, or None if not found."""
        row = self._conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if row and row.get("metadata"):
            try:
                row["metadata"] = json.loads(row["metadata"])
            except json.JSONDecodeError:
                row["metadata"] = {}
        return row

    def list_sessions(self, limit: int = 100) -> list[dict]:
        """List sessions for this user, most recently updated first."""
        rows = self._conn.execute(
            "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        for row in rows:
            if row.get("metadata"):
                try:
                    row["metadata"] = json.loads(row["metadata"])
                except json.JSONDecodeError:
                    row["metadata"] = {}
        return rows

    def touch_session(self, session_id: str) -> None:
        """Update the updated_at timestamp of a session."""
        self._conn.execute(
            "UPDATE sessions SET updated_at = ? WHERE id = ?",
            (_now_iso(), session_id),
        )
        self._conn.commit()

    # ── Message Management ──────────────────────────────────────────────

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        tool_calls: list[dict] | None = None,
    ) -> int:
        """Append a message to a session and return its row ID.

        Args:
            session_id: The session to append to.
            role: One of 'user', 'assistant', 'system', 'tool'.
            content: The message text content.
            tool_calls: Optional list of tool call dicts.

        Returns:
            The auto-incremented message ID.
        """
        tool_calls_json = json.dumps(tool_calls, ensure_ascii=False) if tool_calls else None
        now = _now_iso()
        cursor = self._conn.execute(
            """INSERT INTO messages (session_id, role, content, tool_calls, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (session_id, role, content, tool_calls_json, now),
        )
        # Also insert into FTS index
        msg_id = cursor.lastrowid
        self._conn.execute(
            "INSERT INTO messages_fts (rowid, content) VALUES (?, ?)",
            (msg_id, content),
        )
        self.touch_session(session_id)
        self._conn.commit()
        return msg_id

    def get_messages(self, session_id: str, limit: int = 1000) -> list[dict]:
        """Get messages for a session, ordered by creation time.

        Args:
            session_id: The session ID.
            limit: Maximum number of messages to return.

        Returns:
            List of message dicts with keys: id, session_id, role, content,
            tool_calls, created_at.
        """
        rows = self._conn.execute(
            """SELECT * FROM messages
               WHERE session_id = ?
               ORDER BY created_at ASC
               LIMIT ?""",
            (session_id, limit),
        ).fetchall()
        for row in rows:
            if row.get("tool_calls"):
                try:
                    row["tool_calls"] = json.loads(row["tool_calls"])
                except json.JSONDecodeError:
                    row["tool_calls"] = None
        return rows

    # ── Full-Text Search ────────────────────────────────────────────────

    def search_messages(self, query: str, limit: int = 10) -> list[dict]:
        """Search messages using FTS5 full-text index.

        Args:
            query: The search query string.
            limit: Maximum number of results.

        Returns:
            List of matched message dicts with an extra 'rank' field.
        """
        # Use FTS5 with BM25 ranking
        rows = self._conn.execute(
            """SELECT m.*, rank
               FROM messages_fts f
               JOIN messages m ON f.rowid = m.id
               WHERE messages_fts MATCH ?
               ORDER BY rank
               LIMIT ?""",
            (query, limit),
        ).fetchall()
        for row in rows:
            if row.get("tool_calls"):
                try:
                    row["tool_calls"] = json.loads(row["tool_calls"])
                except json.JSONDecodeError:
                    row["tool_calls"] = None
        return rows

    # ── Persistent Memories ─────────────────────────────────────────────

    def save_memory(
        self,
        category: str,
        content: str,
        importance: float = 0.5,
    ) -> int:
        """Save a persistent memory entry.

        Args:
            category: Memory category (e.g., 'user_preference', 'project_context').
            content: The memory content.
            importance: Importance score (0.0 to 1.0).

        Returns:
            The auto-incremented memory ID.
        """
        now = _now_iso()
        cursor = self._conn.execute(
            """INSERT INTO memories (category, content, importance, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?)""",
            (category, content, importance, now, now),
        )
        self._conn.commit()
        return cursor.lastrowid

    def get_memories(self, category: str | None = None, limit: int = 100) -> list[dict]:
        """Get persistent memories, optionally filtered by category.

        Results are sorted by importance (highest first).

        Args:
            category: Optional category filter.
            limit: Maximum number of memories to return.

        Returns:
            List of memory dicts.
        """
        if category:
            rows = self._conn.execute(
                """SELECT * FROM memories
                   WHERE category = ?
                   ORDER BY importance DESC
                   LIMIT ?""",
                (category, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """SELECT * FROM memories
                   ORDER BY importance DESC
                   LIMIT ?""",
                (limit,),
            ).fetchall()
        return rows

    def update_memory(
        self,
        memory_id: int,
        content: str | None = None,
        importance: float | None = None,
        category: str | None = None,
    ) -> None:
        """Update an existing memory entry.

        Args:
            memory_id: The memory ID.
            content: New content (None = keep existing).
            importance: New importance (None = keep existing).
            category: New category (None = keep existing).
        """
        updates = {"updated_at": _now_iso()}
        if content is not None:
            updates["content"] = content
        if importance is not None:
            updates["importance"] = importance
        if category is not None:
            updates["category"] = category

        set_clause = ", ".join(f"{k} = ?" for k in updates)
        values = list(updates.values()) + [memory_id]
        self._conn.execute(
            f"UPDATE memories SET {set_clause} WHERE id = ?",
            values,
        )
        self._conn.commit()

    def delete_memory(self, memory_id: int) -> None:
        """Delete a memory entry by ID."""
        self._conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        self._conn.commit()

    def close(self) -> None:
        """Close the database connection."""
        if self._conn:
            self._conn.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
