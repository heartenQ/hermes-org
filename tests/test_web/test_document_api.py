"""Tests for web document upload and management API."""

import io

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def web_client(test_config, temp_dir):
    """Create a FastAPI test client with a test KB."""
    from hermes_org.web.app import create_web_app

    app = create_web_app(test_config)
    client = TestClient(app)
    # Pre-create a KB for tests
    client.post("/api/knowledge", json={"name": "test_kb"})
    return client


class TestDocumentAPI:
    """Test document upload and management."""

    def test_upload_document(self, web_client):
        """Should be able to upload a text file."""
        file_content = b"This is a test document for the knowledge base."
        response = web_client.post(
            "/api/knowledge/test_kb/documents",
            files={"file": ("test.txt", io.BytesIO(file_content), "text/plain")},
        )
        assert response.status_code == 201
        data = response.json()
        assert data["doc_name"] == "test.txt"
        assert data["chunk_count"] > 0

    def test_upload_markdown_document(self, web_client):
        """Should handle markdown file uploads."""
        file_content = b"# Test Doc\n\nThis is **markdown** content."
        response = web_client.post(
            "/api/knowledge/test_kb/documents",
            files={"file": ("doc.md", io.BytesIO(file_content), "text/markdown")},
        )
        assert response.status_code == 201

    def test_upload_empty_file(self, web_client):
        """Empty file upload should return error."""
        response = web_client.post(
            "/api/knowledge/test_kb/documents",
            files={"file": ("empty.txt", io.BytesIO(b""), "text/plain")},
        )
        assert response.status_code == 400

    def test_list_documents(self, web_client):
        """Should list documents in a knowledge base."""
        # Upload a doc first
        web_client.post(
            "/api/knowledge/test_kb/documents",
            files={"file": ("doc1.txt", io.BytesIO(b"Content one"), "text/plain")},
        )
        web_client.post(
            "/api/knowledge/test_kb/documents",
            files={"file": ("doc2.txt", io.BytesIO(b"Content two"), "text/plain")},
        )

        response = web_client.get("/api/knowledge/test_kb/documents")
        assert response.status_code == 200
        data = response.json()
        assert len(data) >= 2

    def test_delete_document(self, web_client):
        """Should be able to delete a document."""
        upload_resp = web_client.post(
            "/api/knowledge/test_kb/documents",
            files={"file": ("to_delete.txt", io.BytesIO(b"content"), "text/plain")},
        )
        doc_name = upload_resp.json()["doc_name"]

        delete_resp = web_client.delete(f"/api/knowledge/test_kb/documents/{doc_name}")
        assert delete_resp.status_code == 200

    def test_retrieve_from_kb(self, web_client):
        """Should be able to retrieve content from a KB."""
        # Upload content first
        web_client.post(
            "/api/knowledge/test_kb/documents",
            files={"file": ("info.txt", io.BytesIO(b"The deployment process uses Docker Compose for orchestration."), "text/plain")},
        )

        response = web_client.post(
            "/api/knowledge/test_kb/retrieve",
            json={"query": "deployment process"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "total" in data
        assert "chunks" in data
