"""Tests for hermes_org.memory.shared — Team shared memory."""

import pytest


class TestSharedMemory:
    """Test team shared memory operations."""

    def test_create_shared_store(self, test_config):
        """Shared memory store should be creatable."""
        from hermes_org.memory.shared import SharedMemoryStore

        shared = SharedMemoryStore(test_config)
        assert shared.db_path.exists()

    def test_add_shared_memory(self, test_config, user_id):
        """Should be able to add a memory tagged as shared by a user."""
        from hermes_org.memory.shared import SharedMemoryStore

        shared = SharedMemoryStore(test_config)
        mem_id = shared.add(
            category="team_knowledge",
            content="The CI pipeline uses GitHub Actions",
            shared_by=user_id,
        )
        assert mem_id > 0

    def test_get_shared_memories(self, test_config, user_id):
        """Should retrieve all shared memories."""
        from hermes_org.memory.shared import SharedMemoryStore

        shared = SharedMemoryStore(test_config)
        shared.add("team_knowledge", "Knowledge A", shared_by=user_id)
        shared.add("team_knowledge", "Knowledge B", shared_by="ou_other_user")

        memories = shared.get_all()
        assert len(memories) >= 2

    def test_shared_memory_has_sharer_info(self, test_config, user_id):
        """Each shared memory should record who shared it."""
        from hermes_org.memory.shared import SharedMemoryStore

        shared = SharedMemoryStore(test_config)
        mem_id = shared.add("cat", "Content", shared_by=user_id)

        memories = shared.get_all()
        found = [m for m in memories if m["id"] == mem_id]
        assert len(found) == 1
        assert found[0]["shared_by"] == user_id

    def test_remove_shared_memory(self, test_config, user_id):
        """Should be able to unshare a memory."""
        from hermes_org.memory.shared import SharedMemoryStore

        shared = SharedMemoryStore(test_config)
        mem_id = shared.add("cat", "Content", shared_by=user_id)
        shared.remove(mem_id)
        assert shared.get_all() == []

    def test_get_by_category(self, test_config, user_id):
        """Should filter shared memories by category."""
        from hermes_org.memory.shared import SharedMemoryStore

        shared = SharedMemoryStore(test_config)
        shared.add("team_docs", "Documentation process", shared_by=user_id)
        shared.add("team_conventions", "Naming conventions", shared_by=user_id)

        docs = shared.get_by_category("team_docs")
        assert len(docs) == 1
        assert docs[0]["category"] == "team_docs"

    def test_search_shared(self, test_config, user_id):
        """Should be able to FTS5 search shared memories."""
        from hermes_org.memory.shared import SharedMemoryStore

        shared = SharedMemoryStore(test_config)
        shared.add("team", "The deployment process uses Docker Compose", shared_by=user_id)
        shared.add("team", "The database is PostgreSQL", shared_by=user_id)

        results = shared.search("Docker")
        assert len(results) >= 1
        assert "Docker" in results[0]["content"]
