"""Tests for memory_agent/embeddings.py."""

import pytest
from unittest.mock import MagicMock, patch

from memory_agent.config import LLMConfig, MemoryConfig
from memory_agent.embeddings import EmbeddingEngine


@pytest.fixture
def llm_config():
    return LLMConfig(base_url="http://127.0.0.1:8000", embedding_model="text-embedding-3-small")


@pytest.fixture
def engine(llm_config):
    return EmbeddingEngine(llm_config)


# ---------------------------------------------------------------------------
# EmbeddingEngine
# ---------------------------------------------------------------------------

class TestEmbeddingEngine:
    def test_stats(self, engine):
        s = engine.stats()
        assert s["model"] == "text-embedding-3-small"
        assert "available" in s

    @patch("memory_agent.embeddings.litellm")
    def test_embed_single(self, mock_litellm, engine):
        mock_resp = MagicMock()
        mock_resp.data = [MagicMock(embedding=[0.1, 0.2])]
        mock_litellm.embedding.return_value = mock_resp
        result = engine.embed("hello")
        assert len(result) == 2
        assert result[0] == 0.1

    @patch("memory_agent.embeddings.litellm")
    def test_embed_batch(self, mock_litellm, engine):
        mock_resp = MagicMock()
        mock_resp.data = [
            MagicMock(embedding=[0.1, 0.2]),
            MagicMock(embedding=[0.3, 0.4]),
        ]
        mock_litellm.embedding.return_value = mock_resp
        results = engine.embed_batch(["hello", "world"])
        assert len(results) == 2

    @patch("memory_agent.embeddings.litellm")
    def test_embed_fallback_on_error(self, mock_litellm, engine):
        mock_litellm.embedding.side_effect = Exception("fail")
        result = engine.embed("hello")
        assert len(result) > 0
        assert all(v == 0.0 for v in result)

    @patch("memory_agent.embeddings.litellm")
    def test_embed_batch_fallback_on_error(self, mock_litellm, engine):
        mock_litellm.embedding.side_effect = Exception("fail")
        results = engine.embed_batch(["a", "b"])
        assert len(results) == 2
        assert all(len(r) > 0 for r in results)