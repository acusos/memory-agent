"""Tests for memory_agent/config.py."""

import pytest

from memory_agent.config import IntegrationConfig, MemoryConfig, QdrantConfig, LLMConfig


def test_default_config():
    config = MemoryConfig()
    assert config.qdrant.host == "127.0.0.1"
    assert config.qdrant.port == 6333
    assert config.llm.base_url == "http://192.168.20.116:4000"
    assert config.llm.embedding_model == "text-embedding-3-small"
    assert config.max_search_results == 10
    assert config.chunk_size == 1000
    assert config.retention_days == 30


def test_qdrant_config():
    q = QdrantConfig(host="10.0.0.1", port=8081, collection="test", vector_size=768)
    assert q.host == "10.0.0.1"
    assert q.port == 8081
    assert q.collection == "test"
    assert q.vector_size == 768
    assert q.distance == "Cosine"


def test_llm_config():
    l = LLMConfig(model="gpt-4o", temperature=0.5, embedding_model="text-embedding-3-large")
    assert l.model == "gpt-4o"
    assert l.temperature == 0.5
    assert l.embedding_model == "text-embedding-3-large"


def test_integration_config():
    i = IntegrationConfig(openhands_enabled=False, openwebui_enabled=True)
    assert not i.openhands_enabled
    assert i.openwebui_enabled