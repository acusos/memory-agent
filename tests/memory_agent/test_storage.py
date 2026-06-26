"""Tests for memory_agent/storage.py."""

import pytest
from unittest.mock import MagicMock, patch

from memory_agent.config import MemoryConfig, QdrantConfig
from memory_agent.storage import Memory, SearchResult, QdrantStore


@pytest.fixture
def config():
    return MemoryConfig(
        qdrant=QdrantConfig(host="127.0.0.1", port=6333, collection="test_memory"),
    )


@pytest.fixture
def store(config):
    """Return a store with lazy init (no real Qdrant connection)."""
    return QdrantStore(config, lazy=True)


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------

class TestMemory:
    def test_defaults(self):
        m = Memory(id="m1", content="hello", source="openhands")
        assert m.id == "m1"
        assert m.content == "hello"
        assert m.source == "openhands"
        assert m.metadata == {}
        assert m.embedding == []

    def test_auto_id(self):
        m = Memory(content="hi", source="test")
        assert m.id is not None
        assert len(m.id) == 36  # UUID length

    def test_auto_timestamp(self):
        m = Memory(id="m1", content="hi", source="test")
        assert m.timestamp is not None
        assert "T" in m.timestamp


# ---------------------------------------------------------------------------
# QdrantStore (lazy)
# ---------------------------------------------------------------------------

class TestQdrantStoreLazy:
    def test_lazy_does_not_connect(self, store):
        assert store._connected is False
        assert store.client is None

    def test_store_connects_on_operation(self, store):
        with pytest.raises(ConnectionError):
            store.get_stats()

    def test_ensure_connected_raises(self, store):
        with pytest.raises(ConnectionError):
            store._ensure_connected()


class TestQdrantStoreEager:
    def test_eager_connects(self, config):
        with pytest.raises(ConnectionError):
            QdrantStore(config, lazy=False)

    @patch("memory_agent.storage.QdrantClient")
    def test_eager_succeeds_when_client_ok(self, mock_qdrant, config):
        mock_client = MagicMock()
        mock_qdrant.return_value = mock_client
        mock_client.get_collections.return_value.collections = []
        store = QdrantStore(config, lazy=False)
        assert store._connected is True
        mock_client.create_collection.assert_called_once()


# ---------------------------------------------------------------------------
# SearchResult
# ---------------------------------------------------------------------------

class TestSearchResult:
    def test_fields(self):
        m = Memory(id="m1", content="hi", source="test")
        r = SearchResult(memory=m, score=0.92)
        assert r.memory.id == "m1"
        assert r.score == 0.92