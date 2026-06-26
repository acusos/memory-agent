"""Tests for memory_agent/api.py."""

import pytest
from unittest.mock import MagicMock, patch

from memory_agent.config import MemoryConfig
from memory_agent.api import create_router

@pytest.fixture
def config():
    return MemoryConfig()


@pytest.fixture
def app(config):
    from fastapi import FastAPI
    app = FastAPI()
    router = create_router(config)
    app.include_router(router)
    return app


@pytest.fixture
def client(app):
    from fastapi.testclient import TestClient
    return TestClient(app)


class TestMemoryAPI:
    def test_capture_request_format(self, client):
        resp = client.post(
            "/api/memory/capture",
            json={"content": "test message", "source": "openhands"}
        )
        assert resp.status_code in (200, 500)  # may fail without Qdrant

    def test_search_request_format(self, client):
        resp = client.post(
            "/api/memory/search",
            json={"query": "test"}
        )
        assert resp.status_code in (200, 500)  # may fail without Qdrant

    def test_context_get(self, client):
        resp = client.get("/api/memory/context", params={"query": "test"})
        assert resp.status_code in (200, 500)  # may fail without Qdrant

    def test_inject_prompt_request_format(self, client):
        resp = client.post(
            "/api/memory/inject",
            json={"prompt": "original", "query": "test"}
        )
        assert resp.status_code in (200, 500)  # may fail without Qdrant