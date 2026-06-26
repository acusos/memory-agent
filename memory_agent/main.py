"""Entry point for the Memory Agent.

Sets up and runs the Memory Agent with FastAPI.
"""

from __future__ import annotations

import os
from typing import Any, Dict

from fastapi import FastAPI
from memory_agent.config import MemoryConfig
from memory_agent.api import create_router

def create_app(config: MemoryConfig | None = None) -> FastAPI:
    """Create a FastAPI app with the Memory Agent.

    Args:
        config: Optional memory agent configuration.

    Returns:
        A FastAPI application.
    """
    if config is None:
        config = MemoryConfig()

    app = FastAPI(title="Memory Agent", version="0.1.0")

    # Add the memory agent router
    memory_router = create_router(config)
    app.include_router(memory_router)

    @app.get("/health")
    def health() -> Dict[str, str]:
        """Health check endpoint."""
        return {"status": "ok"}

    return app

def main() -> None:
    """Run the Memory Agent."""
    import uvicorn

    config = MemoryConfig()
    app = create_app(config)

    port = int(os.getenv("MEMORY_AGENT_PORT", "8000"))

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port,
        log_level="info",
    )

if __name__ == "__main__":
    main()
