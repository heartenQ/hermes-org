"""Integration tests combining multiple hermes-org modules."""

import hashlib
import math
import tempfile
from pathlib import Path

import pytest


class TestMemoryAndSkillsIntegration:
    """Integration: memory + skills modules used together."""

    def test_user_with_skills_and_memory(self, test_config, user_id, temp_dir):
        """User should be able to have isolated memory and custom skills."""
        from hermes_org.memory.session import SessionManager
        from hermes_org.skills.loader import SkillLoader

        # Set up user memory
        mgr = SessionManager(test_config, user_id)
        mgr.start_session()
        mgr.add_user_message("Hello, I need help with deployment")
        mgr.add_assistant_message("Sure! Let me check the deploy skill.")

        # Set up user skills
        user_skills = test_config.user_skills_dir(user_id)
        user_skills.mkdir(parents=True, exist_ok=True)
        (user_skills / "deploy").mkdir(parents=True, exist_ok=True)
        (user_skills / "deploy" / "SKILL.md").write_text(
            "---\nname: deploy\ndescription: Custom deploy steps\n---\n# Deploy\n",
            encoding="utf-8",
        )

        # Load skills
        loader = SkillLoader(test_config)
        skills = loader.load_skills(user_id, baseline_dir=temp_dir / "bl")
        assert "deploy" in skills

        # Verify memory isolation
        context = mgr.get_context()
        assert len(context) == 2


class TestRagAndWebIntegration:
    """Integration: RAG + Web API used together."""

    def test_upload_and_retrieve_flow(self, test_config, temp_dir):
        """Full flow: upload document via web, retrieve via web API."""
        from fastapi.testclient import TestClient
        from hermes_org.web.app import create_web_app

        app = create_web_app(test_config)
        client = TestClient(app)

        # Create KB
        client.post("/api/knowledge", json={"name": "integration_test"})

        # Upload document via web API
        import io
        resp = client.post(
            "/api/knowledge/integration_test/documents",
            files={
                "file": ("guide.txt",
                         io.BytesIO(b"Docker deployment: use docker-compose up -d"),
                         "text/plain")
            },
        )
        assert resp.status_code == 201
        assert resp.json()["chunk_count"] >= 1

        # Retrieve via web API (uses same store internally)
        retrieve_resp = client.post(
            "/api/knowledge/integration_test/retrieve",
            json={"query": "how to deploy with Docker", "top_k": 5},
        )
        assert retrieve_resp.status_code == 200
        result = retrieve_resp.json()
        assert result["total"] >= 1


class TestFeishuAndMemoryIntegration:
    """Integration: Feishu events + memory system."""

    def test_feishu_event_to_memory_flow(self, test_config, temp_dir):
        """A Feishu event should map to the correct user's memory."""
        from tests.fakes.feishu_events import make_text_message
        from hermes_org.gateway.feishu import extract_user_id, extract_text
        from hermes_org.memory.session import SessionManager

        # Simulate incoming Feishu message
        event = make_text_message(open_id="ou_real_user", content='{"text": "Help me with RAG"}')

        user_id = extract_user_id(event)
        text = extract_text(event)

        assert user_id == "ou_real_user"
        assert "RAG" in text

        # Route to user's memory
        mgr = SessionManager(test_config, user_id)
        mgr.start_session()
        mgr.add_user_message(text)

        assert mgr.active_session_id is not None
        context = mgr.get_context()
        assert len(context) == 1
        assert context[0]["content"] == "Help me with RAG"


class TestFullPipeline:
    """End-to-end: feishu event → memory → RAG retrieval."""

    def test_e2e_message_to_retrieval(self, test_config, temp_dir):
        """Simulate full pipeline: user asks question, agent retrieves from KB."""
        from tests.fakes.feishu_events import make_text_message
        from hermes_org.gateway.feishu import extract_user_id, extract_text
        from hermes_org.memory.session import SessionManager
        from hermes_org.rag.tool import ragflow_retrieve

        # 1. Receive message from feishu
        event = make_text_message(open_id="ou_team_member", content='{"text": "How do we deploy?"}')

        user_id = extract_user_id(event)
        text = extract_text(event)

        # 2. Store in user's memory
        mgr = SessionManager(test_config, user_id)
        mgr.start_session()
        mgr.add_user_message(text)

        # 3. Set up KB with relevant info (simulating prior knowledge ingestion)
        import hashlib, math
        from hermes_org.rag.vector_store import SimpleVectorStore

        store_path = test_config.vector_store_path / "vectors.db"

        def _embed(t, dim=8):
            h = hashlib.md5(t.encode()).digest()
            vals = [(h[i % len(h)] / 127.5) - 1.0 for i in range(dim)]
            norm = math.sqrt(sum(v * v for v in vals))
            return [v / norm for v in vals]

        store = SimpleVectorStore(store_path)
        store.insert(
            [{"chunk_id": "ci1", "content": "We deploy using Docker Compose every Tuesday", "doc_name": "deploy.md", "kb_name": "default", "chunk_index": 0}],
            [_embed("We deploy using Docker Compose every Tuesday")],
        )

        # 4. Agent retrieves from KB
        result = ragflow_retrieve(
            query=text,
            _store=store,
            _embed_fn=_embed,
        )

        assert result["total"] >= 1
        assert "deploy" in result["chunks"][0]["content"].lower()

        # 5. Agent responds (stored in memory)
        mgr.add_assistant_message(
            f"Based on our team docs: {result['chunks'][0]['content']}"
        )
        assert len(mgr.get_context()) == 2
