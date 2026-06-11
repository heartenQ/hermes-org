"""Tests for hermes_org.memory.store — Per-user SQLite memory storage."""

import pytest


class TestMemoryStoreCreate:
    """Test creating and opening per-user memory databases."""

    def test_create_store_for_new_user(self, test_config, user_id):
        """Opening a store for a new user should create the database file."""
        from hermes_org.memory.store import MemoryStore

        store = MemoryStore(test_config, user_id)
        db_path = test_config.user_memory_path(user_id)
        assert db_path.exists()
        assert db_path.stat().st_size > 0

    def test_create_store_creates_tables(self, test_config, user_id):
        """Store should create all required tables on init."""
        from hermes_org.memory.store import MemoryStore

        store = MemoryStore(test_config, user_id)
        tables = store.list_tables()
        assert "sessions" in tables
        assert "messages" in tables
        assert "memories" in tables

    def test_create_store_creates_fts(self, test_config, user_id):
        """Store should create FTS5 virtual table for full-text search."""
        from hermes_org.memory.store import MemoryStore

        store = MemoryStore(test_config, user_id)
        tables = store.list_tables()
        assert "messages_fts" in tables

    def test_reopen_store_is_idempotent(self, test_config, user_id):
        """Opening the same user's store twice should not fail."""
        from hermes_org.memory.store import MemoryStore

        store1 = MemoryStore(test_config, user_id)
        store2 = MemoryStore(test_config, user_id)
        assert store1.db_path == store2.db_path


class TestMemoryStoreSessions:
    """Test session management in memory store."""

    def test_create_session(self, test_config, user_id):
        """Should be able to create a new session."""
        from hermes_org.memory.store import MemoryStore

        store = MemoryStore(test_config, user_id)
        session_id = store.create_session(model="test-model")
        assert session_id is not None
        assert len(session_id) > 0

    def test_create_session_with_metadata(self, test_config, user_id):
        """Sessions should support arbitrary metadata."""
        from hermes_org.memory.store import MemoryStore

        store = MemoryStore(test_config, user_id)
        metadata = {"topic": "testing", "priority": "high"}
        session_id = store.create_session(model="test-model", metadata=metadata)
        session = store.get_session(session_id)
        assert session["metadata"] == metadata

    def test_get_session_returns_none_for_invalid_id(self, test_config, user_id):
        """Getting a nonexistent session should return None."""
        from hermes_org.memory.store import MemoryStore

        store = MemoryStore(test_config, user_id)
        assert store.get_session("nonexistent_id") is None

    def test_list_sessions_empty(self, test_config, user_id):
        """Listing sessions on a new store should return empty list."""
        from hermes_org.memory.store import MemoryStore

        store = MemoryStore(test_config, user_id)
        sessions = store.list_sessions()
        assert sessions == []

    def test_list_sessions_returns_created(self, test_config, user_id):
        """List sessions should return all created sessions."""
        from hermes_org.memory.store import MemoryStore

        store = MemoryStore(test_config, user_id)
        sid1 = store.create_session()
        sid2 = store.create_session()
        sessions = store.list_sessions()
        assert len(sessions) == 2
        session_ids = {s["id"] for s in sessions}
        assert sid1 in session_ids
        assert sid2 in session_ids

    def test_session_updated_at_changes_on_reopen(self, test_config, user_id):
        """Re-opening a session should update the updated_at timestamp."""
        from hermes_org.memory.store import MemoryStore

        store = MemoryStore(test_config, user_id)
        sid = store.create_session()
        first = store.get_session(sid)
        import time

        time.sleep(0.1)
        store.touch_session(sid)
        second = store.get_session(sid)
        assert second["updated_at"] > first["updated_at"]


class TestMemoryStoreMessages:
    """Test message CRUD in memory store."""

    def test_append_message(self, test_config, user_id):
        """Should be able to append a message to a session."""
        from hermes_org.memory.store import MemoryStore

        store = MemoryStore(test_config, user_id)
        sid = store.create_session()
        msg_id = store.append_message(sid, "user", "Hello, world!")
        assert msg_id is not None
        assert msg_id > 0

    def test_get_messages(self, test_config, user_id):
        """Should be able to retrieve messages from a session."""
        from hermes_org.memory.store import MemoryStore

        store = MemoryStore(test_config, user_id)
        sid = store.create_session()
        store.append_message(sid, "user", "Question?")
        store.append_message(sid, "assistant", "Answer.")

        messages = store.get_messages(sid)
        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == "Question?"
        assert messages[1]["role"] == "assistant"
        assert messages[1]["content"] == "Answer."

    def test_get_messages_empty_session(self, test_config, user_id):
        """Getting messages from a session with no messages should return empty list."""
        from hermes_org.memory.store import MemoryStore

        store = MemoryStore(test_config, user_id)
        sid = store.create_session()
        messages = store.get_messages(sid)
        assert messages == []

    def test_append_message_with_tool_calls(self, test_config, user_id):
        """Messages with tool calls should store the tool_calls JSON."""
        from hermes_org.memory.store import MemoryStore

        store = MemoryStore(test_config, user_id)
        sid = store.create_session()
        tool_calls = [{"name": "search", "args": {"query": "test"}}]
        msg_id = store.append_message(sid, "assistant", "Using tool...", tool_calls=tool_calls)
        messages = store.get_messages(sid)
        assert messages[0]["tool_calls"] == tool_calls

    def test_get_messages_invalid_session(self, test_config, user_id):
        """Getting messages for nonexistent session should return empty list."""
        from hermes_org.memory.store import MemoryStore

        store = MemoryStore(test_config, user_id)
        messages = store.get_messages("nonexistent")
        assert messages == []


class TestMemoryStoreSearch:
    """Test FTS5 full-text search on messages."""

    def test_search_finds_content(self, test_config, user_id):
        """Search should find messages containing the query term."""
        from hermes_org.memory.store import MemoryStore

        store = MemoryStore(test_config, user_id)
        sid = store.create_session()
        store.append_message(sid, "user", "Python is a great programming language")
        store.append_message(sid, "assistant", "Yes, Python is very popular")
        store.append_message(sid, "user", "Tell me about JavaScript")

        results = store.search_messages("Python")
        assert len(results) >= 2  # Two messages contain "Python"

    def test_search_returns_no_results(self, test_config, user_id):
        """Search for nonexistent term should return empty list."""
        from hermes_org.memory.store import MemoryStore

        store = MemoryStore(test_config, user_id)
        sid = store.create_session()
        store.append_message(sid, "user", "Hello")

        results = store.search_messages("nonexistent_term_xyzzy")
        assert results == []

    def test_search_is_case_insensitive(self, test_config, user_id):
        """FTS5 search should be case-insensitive."""
        from hermes_org.memory.store import MemoryStore

        store = MemoryStore(test_config, user_id)
        sid = store.create_session()
        store.append_message(sid, "user", "HELLO WORLD")

        results = store.search_messages("hello")
        assert len(results) >= 1

    def test_search_limit(self, test_config, user_id):
        """Search should respect the limit parameter."""
        from hermes_org.memory.store import MemoryStore

        store = MemoryStore(test_config, user_id)
        sid = store.create_session()
        for i in range(10):
            store.append_message(sid, "user", f"Test message number {i}")

        results = store.search_messages("Test", limit=3)
        assert len(results) <= 3


class TestMemoryStoreMemories:
    """Test persistent memory (summaries) CRUD."""

    def test_save_memory(self, test_config, user_id):
        """Should be able to save a persistent memory entry."""
        from hermes_org.memory.store import MemoryStore

        store = MemoryStore(test_config, user_id)
        mem_id = store.save_memory("user_preference", "User prefers short answers", importance=0.8)
        assert mem_id > 0

    def test_get_memories_by_category(self, test_config, user_id):
        """Should be able to filter memories by category."""
        from hermes_org.memory.store import MemoryStore

        store = MemoryStore(test_config, user_id)
        store.save_memory("user_preference", "Prefers short answers")
        store.save_memory("project_context", "Working on hermes-org")
        store.save_memory("user_preference", "Uses dark mode")

        prefs = store.get_memories(category="user_preference")
        assert len(prefs) == 2
        for p in prefs:
            assert p["category"] == "user_preference"

    def test_get_all_memories(self, test_config, user_id):
        """Getting memories without category should return all."""
        from hermes_org.memory.store import MemoryStore

        store = MemoryStore(test_config, user_id)
        store.save_memory("cat1", "Memory 1")
        store.save_memory("cat2", "Memory 2")

        all_memories = store.get_memories()
        assert len(all_memories) == 2

    def test_get_memories_sorted_by_importance(self, test_config, user_id):
        """Memories should be returned sorted by importance (highest first)."""
        from hermes_org.memory.store import MemoryStore

        store = MemoryStore(test_config, user_id)
        store.save_memory("cat", "Low", importance=0.2)
        store.save_memory("cat", "High", importance=0.9)
        store.save_memory("cat", "Medium", importance=0.5)

        memories = store.get_memories()
        assert memories[0]["importance"] >= memories[1]["importance"] >= memories[2]["importance"]

    def test_update_memory(self, test_config, user_id):
        """Should be able to update an existing memory entry."""
        from hermes_org.memory.store import MemoryStore

        store = MemoryStore(test_config, user_id)
        mem_id = store.save_memory("cat", "Original content")
        store.update_memory(mem_id, content="Updated content", importance=1.0)

        memories = store.get_memories()
        assert memories[0]["content"] == "Updated content"
        assert memories[0]["importance"] == 1.0

    def test_delete_memory(self, test_config, user_id):
        """Should be able to delete a memory entry."""
        from hermes_org.memory.store import MemoryStore

        store = MemoryStore(test_config, user_id)
        mem_id = store.save_memory("cat", "Content")
        store.delete_memory(mem_id)
        assert store.get_memories() == []


class TestMemoryStoreIsolation:
    """Test that different users' data is isolated."""

    def test_users_have_separate_sessions(self, test_config, user_id, other_user_id):
        """Sessions created by one user should not be visible to another."""
        from hermes_org.memory.store import MemoryStore

        store_a = MemoryStore(test_config, user_id)
        store_b = MemoryStore(test_config, other_user_id)

        store_a.create_session()
        assert len(store_a.list_sessions()) == 1
        assert len(store_b.list_sessions()) == 0

    def test_users_have_separate_memories(self, test_config, user_id, other_user_id):
        """Memories saved by one user should not be visible to another."""
        from hermes_org.memory.store import MemoryStore

        store_a = MemoryStore(test_config, user_id)
        store_b = MemoryStore(test_config, other_user_id)

        store_a.save_memory("cat", "User A memory")
        assert len(store_a.get_memories()) == 1
        assert len(store_b.get_memories()) == 0

    def test_users_have_separate_search(self, test_config, user_id, other_user_id):
        """Search in one user's store should not return results from another."""
        from hermes_org.memory.store import MemoryStore

        store_a = MemoryStore(test_config, user_id)
        store_b = MemoryStore(test_config, other_user_id)

        sid_a = store_a.create_session()
        store_a.append_message(sid_a, "user", "User A secret message")

        sid_b = store_b.create_session()
        store_b.append_message(sid_b, "user", "User B public message")

        # User B searching should not find User A's message
        results = store_b.search_messages("secret")
        assert results == []

    def test_users_have_separate_database_files(self, test_config, user_id, other_user_id):
        """Different users should have different database files."""
        path_a = test_config.user_memory_path(user_id)
        path_b = test_config.user_memory_path(other_user_id)
        assert path_a != path_b
