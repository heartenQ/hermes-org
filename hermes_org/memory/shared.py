"""Team shared memory store.

A separate SQLite database (data/shared/memory.db) that stores
memories explicitly marked as shared by team members.
"""

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dict_factory(cursor, row) -> dict:
    return {col[0]: row[idx] for idx, col in enumerate(cursor.description)}


class SharedMemoryStore:
    """Team-wide shared memory store.

    All team members can read shared memories. Only the user who shared
    a memory (or an admin) can remove it.

    Usage:
        from hermes_org.config import get_config
        config = get_config()
        shared = SharedMemoryStore(config)
        shared.add("team_knowledge", "The CI pipeline...", shared_by="ou_user_001")
        results = shared.search("CI")
    """

    def __init__(self, config):
        self.db_path = config.shared_memory_path
        parent = self.db_path.parent
        parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
        )
        self._conn.row_factory = _dict_factory
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._create_tables()

    def _create_tables(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS shared_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT,
                content TEXT NOT NULL,
                shared_by TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS shared_fts USING fts5(
                content,
                category,
                content_rowid='id',
                tokenize='unicode61'
            );

            CREATE INDEX IF NOT EXISTS idx_shared_category
                ON shared_memories(category);
            """
        )

    def add(self, category: str, content: str, shared_by: str) -> int:
        """Add a memory to the shared store.

        Args:
            category: Memory category.
            content: Memory content.
            shared_by: Feishu open_id of the user who shared it.

        Returns:
            Auto-incremented memory ID.
        """
        now = _now_iso()
        cursor = self._conn.execute(
            """INSERT INTO shared_memories (category, content, shared_by, created_at)
               VALUES (?, ?, ?, ?)""",
            (category, content, shared_by, now),
        )
        mem_id = cursor.lastrowid
        # Also index in FTS
        self._conn.execute(
            "INSERT INTO shared_fts (rowid, content, category) VALUES (?, ?, ?)",
            (mem_id, content, category),
        )
        self._conn.commit()
        logger.debug("Shared memory %d added by %s", mem_id, shared_by)
        return mem_id

    def get_all(self, limit: int = 100) -> list[dict]:
        """Get all shared memories, newest first."""
        return self._conn.execute(
            "SELECT * FROM shared_memories ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()

    def get_by_category(self, category: str, limit: int = 100) -> list[dict]:
        """Get shared memories filtered by category."""
        return self._conn.execute(
            "SELECT * FROM shared_memories WHERE category = ? ORDER BY created_at DESC LIMIT ?",
            (category, limit),
        ).fetchall()

    def remove(self, memory_id: int) -> None:
        """Remove a shared memory by ID."""
        self._conn.execute(
            "DELETE FROM shared_memories WHERE id = ?", (memory_id,)
        )
        self._conn.execute(
            "DELETE FROM shared_fts WHERE rowid = ?", (memory_id,)
        )
        self._conn.commit()

    def search(self, query: str, limit: int = 10) -> list[dict]:
        """FTS5 search shared memories.

        Args:
            query: Search query string.
            limit: Maximum number of results.

        Returns:
            List of matched memory dicts with rank.
        """
        rows = self._conn.execute(
            """SELECT m.*, rank
               FROM shared_fts f
               JOIN shared_memories m ON f.rowid = m.id
               WHERE shared_fts MATCH ?
               ORDER BY rank
               LIMIT ?""",
            (query, limit),
        ).fetchall()
        return rows

    def close(self) -> None:
        if self._conn:
            self._conn.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
