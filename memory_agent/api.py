"""FastAPI routes for the Memory Agent.

Provides REST endpoints for capture, search, and retrieval.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from memory_agent.config import MemoryConfig
from memory_agent.core import MemoryAgent, MemoryCapture

class CaptureRequest(BaseModel):
    content: str
    source: str
    metadata: Optional[Dict[str, Any]] = None

class SearchRequest(BaseModel):
    query: str
    source: Optional[str] = None
    limit: int = 10

class InjectRequest(BaseModel):
    prompt: str
    query: str
    source: Optional[str] = None
    limit: int = 10

def create_router(config: MemoryConfig) -> APIRouter:
    """Create a FastAPI router with the memory agent attached."""
    agent = MemoryAgent(config)
    r = APIRouter(prefix="/api/memory")

    @r.get("/status")
    def status() -> Dict[str, Any]:
        """Return agent status and statistics."""
        return agent.get_stats()

    @r.post("/capture")
    def capture(req: CaptureRequest):
        """Capture a memory entry."""
        try:
            capture_req = MemoryCapture(content=req.content, source=req.source, metadata=req.metadata)
            ids = agent.capture(capture_req)
            return {"memory_ids": ids, "count": len(ids)}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @r.post("/search")
    def search(req: SearchRequest):
        """Search for relevant memories."""
        try:
            results = agent.search(req.query, source=req.source, limit=req.limit)
            return [
                {
                    "id": result.memory.id,
                    "content": result.memory.content,
                    "source": result.memory.source,
                    "score": result.score,
                    "metadata": result.memory.metadata,
                }
                for result in results
            ]
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @r.get("/context")
    def get_context(query: str, source: Optional[str] = None, limit: int = 10):
        """Get formatted context for a task."""
        try:
            context = agent.get_context(query, source=source, limit=limit)
            return {"context": context}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @r.post("/inject")
    def inject_prompt(req: InjectRequest):
        """Inject relevant context into a prompt."""
        try:
            result = agent.inject_prompt(req.prompt, req.query, source=req.source, limit=req.limit)
            return {"injected_prompt": result}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    return r