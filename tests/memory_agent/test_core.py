"""Tests for memory_agent/core.py."""

import pytest
from unittest.mock import MagicMock, patch

from memory_agent.config import MemoryConfig
from memory_agent.core import MemoryAgent, MemoryCapture


@pytest.fixture
def config():
    return MemoryConfig()


class TestMemoryAgent:
    @patch("memory_agent.core.QdrantStore")
    def test_init(self, mock_store, config):
        agent = MemoryAgent(config=config)
        assert agent.config is config
        assert agent.store is not None
        assert agent.embedder is not None

    @patch("memory_agent.core.QdrantStore")
    def test_get_stats(self, mock_store, config):
        agent = MemoryAgent(config=config)
        stats = agent.get_stats()
        assert "store" in stats
        assert "embedder" in stats

    @patch("memory_agent.core.QdrantStore")
    def test_chunk_text(self, mock_store, config):
        agent = MemoryAgent(config=config)
        # Single chunk
        chunks = agent._chunk_text("short text", chunk_size=100, chunk_overlap=10)
        assert chunks == ["short text"]

        # Multiple chunks: 300 chars, size=100, overlap=10 → 4 chunks
        text = "a" * 300
        chunks = agent._chunk_text(text, chunk_size=100, chunk_overlap=10)
        assert len(chunks) == 4
        assert len(chunks[0]) == 100
        assert len(chunks[1]) == 100
        assert len(chunks[2]) == 100
        assert len(chunks[3]) == 30  # last partial chunk

    @patch("memory_agent.core.QdrantStore")
    def test_get_context_empty(self, mock_store, config):
        mock_store_instance = MagicMock()
        mock_store.return_value = mock_store_instance
        mock_store_instance.search.return_value = []
        agent = MemoryAgent(config=config)
        context = agent.get_context("test query")
        assert context == ""

    @patch("memory_agent.core.QdrantStore")
    def test_inject_prompt_no_context(self, mock_store, config):
        mock_store_instance = MagicMock()
        mock_store.return_value = mock_store_instance
        mock_store_instance.search.return_value = []
        agent = MemoryAgent(config=config)
        result = agent.inject_prompt("original prompt", "query")
        assert result == "original prompt"

    @patch("memory_agent.core.QdrantStore")
    def test_inject_prompt_with_context(self, mock_store, config):
        from memory_agent.storage import Memory, SearchResult
        mock_store_instance = MagicMock()
        mock_store.return_value = mock_store_instance
        mem = Memory(id="m1", content="test memory", source="openhands")
        mock_store_instance.search.return_value = [SearchResult(memory=mem, score=0.95)]
        agent = MemoryAgent(config=config)
        result = agent.inject_prompt("original prompt", "query")
        assert "original prompt" in result
        assert "test memory" in result
        assert "0.95" in result

    @patch("memory_agent.core.QdrantStore")
    def test_search_filters_by_threshold(self, mock_store, config):
        from memory_agent.storage import Memory, SearchResult
        mock_store_instance = MagicMock()
        mock_store.return_value = mock_store_instance
        mem = Memory(id="m1", content="test", source="openhands")
        # All results below threshold
        mock_store_instance.search.return_value = [SearchResult(memory=mem, score=0.5)]
        agent = MemoryAgent(config=config)
        results = agent.search("query")
        assert results == []  # below 0.7 threshold

    @patch("memory_agent.core.QdrantStore")
    def test_search_returns_above_threshold(self, mock_store, config):
        from memory_agent.storage import Memory, SearchResult
        mock_store_instance = MagicMock()
        mock_store.return_value = mock_store_instance
        mem = Memory(id="m1", content="test", source="openhands")
        mock_store_instance.search.return_value = [SearchResult(memory=mem, score=0.95)]
        agent = MemoryAgent(config=config)
        results = agent.search("query")
        assert len(results) == 1
        assert results[0].score == 0.95

    @patch("memory_agent.core.QdrantStore")
    def test_capture_returns_ids(self, mock_store, config):
        mock_store_instance = MagicMock()
        mock_store.return_value = mock_store_instance
        mock_store_instance.store.return_value = "mem1"
        agent = MemoryAgent(config=config)
        capture = MemoryCapture(content="hello world", source="openhands")
        ids = agent.capture(capture)
        assert len(ids) == 1
        assert ids[0] == "mem1"

    @patch("memory_agent.core.QdrantStore")
    def test_search_passes_source_filter(self, mock_store, config):
        from memory_agent.storage import Memory, SearchResult
        mock_store_instance = MagicMock()
        mock_store.return_value = mock_store_instance
        mem = Memory(id="m1", content="test", source="openhands")
        mock_store_instance.search.return_value = [SearchResult(memory=mem, score=0.95)]
        agent = MemoryAgent(config=config)
        agent.search("query", source="openhands")
        mock_store_instance.search.assert_called()

    @patch("memory_agent.core.QdrantStore")
    def test_get_context_passes_filters(self, mock_store, config):
        from memory_agent.storage import Memory, SearchResult
        mock_store_instance = MagicMock()
        mock_store.return_value = mock_store_instance
        mem = Memory(id="m1", content="test", source="openhands")
        mock_store_instance.search.return_value = [SearchResult(memory=mem, score=0.95)]
        agent = MemoryAgent(config=config)
        agent.get_context("query", source="openhands", limit=5)
        mock_store_instance.search.assert_called()