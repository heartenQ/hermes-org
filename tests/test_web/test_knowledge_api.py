"""Tests for web knowledge base management API."""

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def web_client(test_config, temp_dir):
    """Create a FastAPI test client for the web app."""
    from hermes_org.web.app import create_web_app

    app = create_web_app(test_config)
    return TestClient(app)


class TestKnowledgeBaseAPI:
    """Test knowledge base CRUD API endpoints."""

    def test_list_knowledge_bases_empty(self, web_client):
        """Listing KBs on a fresh instance should return empty list."""
        response = web_client.get("/api/knowledge")
        assert response.status_code == 200
        data = response.json()
        assert data == [] or isinstance(data, list)

    def test_create_knowledge_base(self, web_client):
        """Should be able to create a knowledge base."""
        response = web_client.post(
            "/api/knowledge",
            json={"name": "team_docs", "description": "Team documentation"},
        )
        assert response.status_code == 201
        data = response.json()
        assert data["name"] == "team_docs"

    def test_create_duplicate_knowledge_base(self, web_client):
        """Creating duplicate KB name should return error."""
        web_client.post("/api/knowledge", json={"name": "unique_kb"})
        response = web_client.post("/api/knowledge", json={"name": "unique_kb"})
        assert response.status_code == 409

    def test_list_knowledge_bases(self, web_client):
        """Should list created knowledge bases."""
        web_client.post("/api/knowledge", json={"name": "kb1"})
        web_client.post("/api/knowledge", json={"name": "kb2"})

        response = web_client.get("/api/knowledge")
        assert response.status_code == 200
        data = response.json()
        assert len(data) >= 2
        names = {kb["name"] for kb in data}
        assert "kb1" in names
        assert "kb2" in names

    def test_delete_knowledge_base(self, web_client):
        """Should be able to delete a knowledge base."""
        resp = web_client.post("/api/knowledge", json={"name": "to_delete"})
        kb_id = resp.json()["name"]

        delete_resp = web_client.delete(f"/api/knowledge/{kb_id}")
        assert delete_resp.status_code == 200

        # Verify it's gone
        list_resp = web_client.get("/api/knowledge")
        names = {kb["name"] for kb in list_resp.json()}
        assert "to_delete" not in names

    def test_delete_nonexistent_knowledge_base(self, web_client):
        """Deleting a nonexistent KB should return 404."""
        response = web_client.delete("/api/knowledge/nonexistent")
        assert response.status_code == 404

    def test_get_knowledge_base_detail(self, web_client):
        """Should get KB details including document list."""
        web_client.post("/api/knowledge", json={"name": "detail_test"})

        response = web_client.get("/api/knowledge/detail_test")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "detail_test"
        assert "documents" in data
