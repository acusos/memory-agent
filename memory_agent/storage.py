"""Qdrant-backed storage for the Memory Agent.

Handles persistent storage of memories with semantic search capabilities.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from memory_agent.config import MemoryConfig

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http import models
    QDRANT_AVAILABLE = True
except ImportError:
    QdrantClient = None
    QDRANT_AVAILABLE = False

@dataclass
class Memory:
    """A memory entry in the system."""
    id: str = None
    content: str = ""
    source: str = ""
    metadata: Dict[str, Any] = None
    timestamp: str = ""
    embedding: List[float] = None

    def __post_init__(self):
        if not self.id:
            self.id = str(uuid.uuid4())
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()
        if self.metadata is None:
            self.metadata = {}
        if self.embedding is None:
            self.embedding = []

@dataclass
class SearchResult:
    """A result from semantic search."""
    memory: Memory
    score: float

class QdrantStore:
    """Persistent storage for memories using Qdrant."""

    def __init__(self, config: MemoryConfig, lazy: bool = True):
        self.config = config
        self.client: Optional[QdrantClient] = None
        self._connected = False
        if not QDRANT_AVAILABLE:
            raise ImportError("qdrant-client is required")

        if not lazy:
            self._connect()

    def _connect(self) -> None:
        """Connect to Qdrant."""
        try:
            self.client = QdrantClient(
                host=self.config.qdrant.host,
                port=self.config.qdrant.port,
            )
            self._create_collection()
            self._connected = True
        except Exception as e:
            raise ConnectionError(f"Failed to connect to Qdrant: {e}")

    def _ensure_connected(self) -> None:
        """Ensure Qdrant is connected, connecting lazily if needed."""
        if not self._connected:
            self._connect()

    def _create_collection(self) -> None:
        """Create or ensure the memory collection exists."""
        collections = self.client.get_collections().collections
        collection_names = [c.name for c in collections]

        if self.config.qdrant.collection not in collection_names:
            self.client.create_collection(
                collection_name=self.config.qdrant.collection,
                vectors_config=models.VectorParams(
                    size=self.config.qdrant.vector_size,
                    distance=models.Distance[self.config.qdrant.distance.upper()],
                ),
                optimizers_config=models.OptimizersConfigDiff(
                    default_segment_number=5,
                ),
            )

    def store(self, memory: Memory) -> str:
        """Store a memory in Qdrant.

        Args:
            memory: The memory to store.

        Returns:
            The memory ID.
        """
        self._ensure_connected()
        self.client.upsert(
            collection_name=self.config.qdrant.collection,
            points=[
                models.PointStruct(
                    id=memory.id,
                    vector=memory.embedding,
                    payload={
                        "content": memory.content,
                        "source": memory.source,
                        "timestamp": memory.timestamp,
                        "metadata": memory.metadata,
                    },
                )
            ],
        )
        return memory.id

    def search(
        self,
        query_embedding: List[float],
        source: Optional[str] = None,
        time_filter: Optional[Tuple[str, str]] = None,
        limit: int = 10,
    ) -> List[SearchResult]:
        """Search for similar memories.

        Args:
            query_embedding: The embedding of the query.
            source: Optional filter by source.
            time_filter: Optional tuple of (start_time, end_time) ISO strings.
            limit: Maximum number of results.

        Returns:
            List of search results with scores.
        """
        self._ensure_connected()
        filter_kwargs = {}
        if source:
            filter_kwargs["must"] = [
                models.FieldCondition(
                    key="source",
                    match=models.MatchValue(value=source),
                )
            ]
        if time_filter:
            start, end = time_filter
            filter_kwargs.setdefault("must", []).append(
                models.FieldCondition(
                    key="timestamp",
                    range=models.Range(gte=start, lte=end),
                )
            )

        search_filter = models.Filter(**filter_kwargs) if filter_kwargs else None

        results = self.client.search(
            collection_name=self.config.qdrant.collection,
            query_vector=query_embedding,
            query_filter=search_filter,
            limit=limit,
        )

        return [
            SearchResult(
                memory=Memory(
                    id=str(point.id),
                    content=point.payload.get("content", ""),
                    source=point.payload.get("source", ""),
                    timestamp=point.payload.get("timestamp", ""),
                    metadata=point.payload.get("metadata", {}),
                ),
                score=point.score,
            )
            for point in results
        ]

    def get_recent(
        self,
        source: Optional[str] = None,
        limit: int = 50,
    ) -> List[Memory]:
        """Get recent memories by timestamp.

        Args:
            source: Optional filter by source.
            limit: Maximum number of results.

        Returns:
            List of recent memories.
        """
        self._ensure_connected()
        filter_kwargs = {}
        if source:
            filter_kwargs["must"] = [
                models.FieldCondition(
                    key="source",
                    match=models.MatchValue(value=source),
                )
            ]

        search_filter = models.Filter(**filter_kwargs) if filter_kwargs else None

        results = self.client.scroll(
            collection_name=self.config.qdrant.collection,
            scroll_filter=search_filter,
            order_by="timestamp",
            direction=models.Direction.Descending,
            limit=limit,
        )

        return [
            Memory(
                id=str(point.id),
                content=point.payload.get("content", ""),
                source=point.payload.get("source", ""),
                timestamp=point.payload.get("timestamp", ""),
                metadata=point.payload.get("metadata", {}),
            )
            for point, _score in results[0]
        ]

    def delete(self, memory_id: str) -> bool:
        """Delete a memory by ID.

        Args:
            memory_id: The ID of the memory to delete.

        Returns:
            True if deleted, False if not found.
        """
        self._ensure_connected()
        try:
            self.client.delete(
                collection_name=self.config.qdrant.collection,
                points_selector=models.PointIdsList(
                    points=[memory_id],
                ),
            )
            return True
        except Exception:
            return False

    def get_stats(self) -> Dict[str, Any]:
        """Get memory storage statistics.

        Returns:
            Dictionary with statistics.
        """
        self._ensure_connected()
        collection_info = self.client.get_collection(self.config.qdrant.collection)
        return {
            "total_memories": collection_info.vectors_count,
            "sources": self._get_source_counts(),
            "oldest_memory": self._get_oldest_timestamp(),
            "newest_memory": self._get_newest_timestamp(),
        }

    def _get_source_counts(self) -> Dict[str, int]:
        """Get memory count per source."""
        counts = {}
        for source in ["openhands", "openwebui", "infrabot", "environment", "command", "conversation"]:
            filter_kwargs = {
                "must": [
                    models.FieldCondition(
                        key="source",
                        match=models.MatchValue(value=source),
                    )
                ]
            }
            search_filter = models.Filter(**filter_kwargs)
            results = self.client.scroll(
                collection_name=self.config.qdrant.collection,
                scroll_filter=search_filter,
                limit=1,
            )
            counts[source] = results[1] if results[1] is not None else 0
        return counts

    def _get_oldest_timestamp(self) -> str:
        """Get the oldest memory timestamp."""
        results = self.client.scroll(
            collection_name=self.config.qdrant.collection,
            order_by="timestamp",
            direction=models.Direction.Ascending,
            limit=1,
        )
        if results[0]:
            return results[0][0].payload.get("timestamp", "")
        return ""

    def _get_newest_timestamp(self) -> str:
        """Get the newest memory timestamp."""
        results = self.client.scroll(
            collection_name=self.config.qdrant.collection,
            order_by="timestamp",
            direction=models.Direction.Descending,
            limit=1,
        )
        if results[0]:
            return results[0][0].payload.get("timestamp", "")
        return ""