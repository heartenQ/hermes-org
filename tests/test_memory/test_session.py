"""Tests for hermes_org.memory.session — SessionManager wrapper."""

import pytest


class TestSessionManager:
    """Test the SessionManager high-level wrapper."""

    def test_start_session(self, test_config, user_id):
        """Starting a session should create one and set it active."""
        from hermes_org.memory.session import SessionManager

        mgr = SessionManager(test_config, user_id)
        sid = mgr.start_session(model="test-model")
        assert sid is not None
        assert mgr.active_session_id == sid

    def test_auto_start_session_on_message(self, test_config, user_id):
        """Adding a message without starting a session should auto-start one."""
        from hermes_org.memory.session import SessionManager

        mgr = SessionManager(test_config, user_id)
        assert mgr.active_session_id is None
        mgr.add_user_message("Hello")
        assert mgr.active_session_id is not None

    def test_add_user_message(self, test_config, user_id):
        """Should add a user message."""
        from hermes_org.memory.session import SessionManager

        mgr = SessionManager(test_config, user_id)
        mgr.start_session()
        msg_id = mgr.add_user_message("User says hi")
        assert msg_id > 0

    def test_add_assistant_message(self, test_config, user_id):
        """Should add an assistant message."""
        from hermes_org.memory.session import SessionManager

        mgr = SessionManager(test_config, user_id)
        mgr.start_session()
        msg_id = mgr.add_assistant_message("Assistant replies")
        assert msg_id > 0

    def test_get_context(self, test_config, user_id):
        """Context should return messages in the right format."""
        from hermes_org.memory.session import SessionManager

        mgr = SessionManager(test_config, user_id)
        mgr.start_session()
        mgr.add_user_message("Question?")
        mgr.add_assistant_message("Answer.")

        context = mgr.get_context()
        assert len(context) == 2
        assert context[0]["role"] == "user"
        assert context[0]["content"] == "Question?"
        assert context[1]["role"] == "assistant"
        assert context[1]["content"] == "Answer."

    def test_get_context_empty_session(self, test_config, user_id):
        """Context for a new session should be empty list."""
        from hermes_org.memory.session import SessionManager

        mgr = SessionManager(test_config, user_id)
        mgr.start_session()
        assert mgr.get_context() == []

    def test_get_context_no_active_session(self, test_config, user_id):
        """Context with no active session should be empty list."""
        from hermes_org.memory.session import SessionManager

        mgr = SessionManager(test_config, user_id)
        assert mgr.get_context() == []

    def test_search_history(self, test_config, user_id):
        """Should search across all sessions."""
        from hermes_org.memory.session import SessionManager

        mgr = SessionManager(test_config, user_id)
        mgr.start_session()
        mgr.add_user_message("I love Python programming")
        mgr.add_assistant_message("Python is a great language")

        # Start a new session
        mgr.start_session()
        mgr.add_user_message("What about Rust?")

        results = mgr.search_history("Python")
        assert len(results) >= 2  # Both user and assistant messages contain "Python"

    def test_resume_session(self, test_config, user_id):
        """Should be able to resume an existing session."""
        from hermes_org.memory.session import SessionManager

        mgr = SessionManager(test_config, user_id)
        sid = mgr.start_session()
        mgr.add_user_message("Message in session 1")

        # Create another session
        sid2 = mgr.start_session()
        mgr.add_user_message("Message in session 2")

        # Resume first session
        assert mgr.resume_session(sid) is True
        assert mgr.active_session_id == sid

    def test_resume_nonexistent_session(self, test_config, user_id):
        """Resuming a nonexistent session should return False."""
        from hermes_org.memory.session import SessionManager

        mgr = SessionManager(test_config, user_id)
        assert mgr.resume_session("nonexistent") is False

    def test_list_recent_sessions(self, test_config, user_id):
        """Should list recent sessions."""
        from hermes_org.memory.session import SessionManager

        mgr = SessionManager(test_config, user_id)
        mgr.start_session()
        mgr.start_session()

        sessions = mgr.list_recent_sessions()
        assert len(sessions) == 2

    def test_get_memory_context(self, test_config, user_id):
        """Should return persisted memories."""
        from hermes_org.memory.session import SessionManager

        mgr = SessionManager(test_config, user_id)
        mgr.store.save_memory("pref", "User likes short answers", importance=0.8)
        mgr.store.save_memory("context", "Works on hermes-org", importance=0.5)

        memories = mgr.get_memory_context()
        assert len(memories) == 2
        # Sorted by importance
        assert memories[0]["importance"] >= memories[1]["importance"]

    def test_session_manager_uses_isolated_store(self, test_config, user_id, other_user_id):
        """SessionManagers for different users should be isolated."""
        from hermes_org.memory.session import SessionManager

        mgr_a = SessionManager(test_config, user_id)
        mgr_b = SessionManager(test_config, other_user_id)

        mgr_a.start_session()
        mgr_a.add_user_message("User A message")

        mgr_b.start_session()
        mgr_b.add_user_message("User B message")

        # User B should not see User A's message
        results_b = mgr_b.search_history("User A")
        assert results_b == []
