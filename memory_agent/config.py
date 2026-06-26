"""Memory Agent configuration."""

from dataclasses import dataclass, field
from typing import List, Optional

from dataclasses import dataclass, field
from typing import Any

import os

@dataclass
class QdrantConfig:
    """Qdrant vector store configuration."""
    host: str = os.getenv("QDRANT_HOST", "127.0.0.1")
    port: int = int(os.getenv("QDRANT_PORT", "6333"))
    collection: str = os.getenv("QDRANT_COLLECTION", "memory")
    distance: str = os.getenv("QDRANT_DISTANCE", "Cosine")
    vector_size: int = int(os.getenv("QDRANT_VECTOR_SIZE", "1536"))

@dataclass
class LLMConfig:
    """LLM configuration for embeddings and analysis."""
    base_url: str = os.getenv("LLM_BASE_URL", "http://192.168.20.116:4000")
    model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    api_key: str = os.getenv("LLM_API_KEY", "local")
    temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))

@dataclass
class MemoryConfig:
    """Memory Agent configuration."""
    qdrant: QdrantConfig = field(default_factory=QdrantConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    max_search_results: int = int(os.getenv("MAX_SEARCH_RESULTS", "10"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    retention_days: int = int(os.getenv("RETENTION_DAYS", "30"))
    max_embeddings_per_batch: int = int(os.getenv("MAX_EMBEDDINGS_PER_BATCH", "32"))
    similarity_threshold: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.7"))

@dataclass
class IntegrationConfig:
    """Configuration for agent integrations."""
    openhands_enabled: bool = os.getenv("OPENHANDS_ENABLED", "true").lower() == "true"
    openwebui_enabled: bool = os.getenv("OPENWEBUI_ENABLED", "true").lower() == "true"
    infrabot_enabled: bool = os.getenv("INFRABOT_ENABLED", "true").lower() == "true"
