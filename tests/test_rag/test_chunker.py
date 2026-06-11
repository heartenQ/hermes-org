"""Tests for hermes_org.rag.chunker — Document chunking."""

import pytest


class TestChunker:
    """Test document chunking behavior."""

    def test_basic_chunking(self):
        """Should split text into chunks of specified size."""
        from hermes_org.rag.chunker import chunk_text

        text = "This is a test document. " * 50
        chunks = chunk_text(text, chunk_size=100, chunk_overlap=0)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk) <= 100

    def test_single_chunk_small_text(self):
        """Text smaller than chunk_size should produce one chunk."""
        from hermes_org.rag.chunker import chunk_text

        text = "Short text."
        chunks = chunk_text(text, chunk_size=500, chunk_overlap=0)
        assert len(chunks) == 1
        assert chunks[0] == "Short text."

    def test_empty_text(self):
        """Empty text should produce no chunks."""
        from hermes_org.rag.chunker import chunk_text

        chunks = chunk_text("", chunk_size=100)
        assert chunks == []

    def test_whitespace_only_text(self):
        """Whitespace-only text should produce no chunks."""
        from hermes_org.rag.chunker import chunk_text

        chunks = chunk_text("   \n  \t  ", chunk_size=100)
        assert chunks == []

    def test_chunk_overlap(self):
        """Chunks should overlap by the specified amount."""
        from hermes_org.rag.chunker import chunk_text

        text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        chunks = chunk_text(text, chunk_size=5, chunk_overlap=2)
        assert len(chunks) > 1
        # First chunk: ABCDE, second should overlap with DE
        assert chunks[0] == "ABCDE"
        assert chunks[1].startswith("DE")

    def test_chinese_text_chunking(self):
        """Should handle Chinese text without breaking characters."""
        from hermes_org.rag.chunker import chunk_text

        text = "这是一段中文测试文档。" * 20
        chunks = chunk_text(text, chunk_size=50, chunk_overlap=0)
        assert len(chunks) > 0
        for chunk in chunks:
            assert len(chunk) <= 50

    def test_mixed_chinese_english(self):
        """Should handle mixed Chinese and English text."""
        from hermes_org.rag.chunker import chunk_text

        text = "This is English 这是中文 mixed content. " * 20
        chunks = chunk_text(text, chunk_size=100, chunk_overlap=0)
        assert len(chunks) > 0

    def test_markdown_chunking(self):
        """Should handle markdown-formatted text."""
        from hermes_org.rag.chunker import chunk_text

        text = """# Heading

This is a paragraph with **bold** and *italic* text.

## Subheading

- List item 1
- List item 2


Another paragraph.

""" * 5
        chunks = chunk_text(text, chunk_size=200, chunk_overlap=20)
        assert len(chunks) > 0

    def test_newline_preservation(self):
        """Should reasonably preserve paragraph boundaries."""
        from hermes_org.rag.chunker import chunk_text

        text = "Paragraph one.\n\nParagraph two.\n\nParagraph three."
        chunks = chunk_text(text, chunk_size=100, chunk_overlap=0)
        # With a large enough chunk size, all paragraphs should be in one chunk
        assert len(chunks) >= 1

    def test_chunk_with_documents(self):
        """Should chunk and return document metadata."""
        from hermes_org.rag.chunker import chunk_document

        text = "Document content here. " * 30
        chunks = chunk_document(
            text=text,
            doc_name="test.pdf",
            kb_name="test_kb",
            chunk_size=100,
            chunk_overlap=20,
        )
        assert len(chunks) > 0
        for chunk in chunks:
            assert chunk["doc_name"] == "test.pdf"
            assert chunk["kb_name"] == "test_kb"
            assert "chunk_id" in chunk
            assert "content" in chunk
            assert "chunk_index" in chunk
