"""Core Memory Agent orchestrator.

Coordinates memory capture, embedding, storage, and retrieval.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from memory_agent.config import MemoryConfig
from memory_agent.storage import QdrantStore, Memory, SearchResult
from memory_agent.embeddings import EmbeddingEngine

@dataclass
class MemoryCapture:
    """Data to capture as a memory entry."""
    content: str
    source: str  # "openhands", "openwebui", "infrabot", "environment", "command", "conversation"
    metadata: Optional[Dict[str, Any]] = None
    chunk_size: int = 1000
    chunk_overlap: int = 200

class MemoryAgent:
    """The Memory Agent orchestrator.

    Coordinates memory capture, embedding, storage, and retrieval.
    Provides semantic search capabilities for future tasks.
    """

    def __init__(self, config: MemoryConfig):
        self.config = config
        self.store = QdrantStore(config)
        self.embedder = EmbeddingEngine(config.llm)

    def capture(self, capture: MemoryCapture) -> List[str]:
        """Capture and store a memory entry.

        Args:
            capture: The data to capture.

        Returns:
            List of memory IDs stored.
        """
        # Chunk content if it exceeds chunk size
        chunks = self._chunk_text(capture.content, capture.chunk_size, capture.chunk_overlap)

        # Generate embeddings
        embeddings = self.embedder.embed_batch(chunks)

        # Store each chunk
        memory_ids = []
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            memory = Memory(
                id=f"{capture.source}_{uuid.uuid4()}",
                content=chunk,
                source=capture.source,
                metadata=capture.metadata or {},
                timestamp=datetime.now(timezone.utc).isoformat(),
                embedding=embedding,
            )
            memory_ids.append(self.store.store(memory))

        return memory_ids

    def search(
        self,
        query: str,
        source: Optional[str] = None,
        time_filter: Optional[Tuple[str, str]] = None,
        limit: int = 10,
    ) -> List[SearchResult]:
        """Search for relevant memories.

        Args:
            query: The search query.
            source: Optional filter by source.
            time_filter: Optional tuple of (start_time, end_time) ISO strings.
            limit: Maximum number of results.

        Returns:
            List of search results with scores.
        """
        # Generate query embedding
        query_embedding = self.embedder.embed(query)

        # Search
        results = self.store.search(
            query_embedding=query_embedding,
            source=source,
            time_filter=time_filter,
            limit=limit,
        )

        # Filter by similarity threshold
        filtered = [
            r for r in results
            if r.score >= self.config.similarity_threshold
        ]

        return filtered

    def get_context(
        self,
        query: str,
        source: Optional[str] = None,
        time_filter: Optional[Tuple[str, str]] = None,
        limit: int = 10,
    ) -> str:
        """Get context for a future task.

        Args:
            query: The query for context.
            source: Optional filter by source.
            time_filter: Optional tuple of (start_time, end_time) ISO strings.
            limit: Maximum number of results.

        Returns:
            Formatted context string.
        """
        results = self.search(
            query=query,
            source=source,
            time_filter=time_filter,
            limit=limit,
        )

        if not results:
            return ""

        # Format results
        context_lines = ["### Relevant Memories"]
        for i, result in enumerate(results, 1):
            context_lines.append(f"- [{result.score:.2f}] {result.memory.content[:500]}")
            if result.memory.metadata:
                context_lines.append(f"  Metadata: {result.memory.metadata}")

        return "\n".join(context_lines)

    def inject_prompt(
        self,
        prompt: str,
        query: str,
        source: Optional[str] = None,
        time_filter: Optional[Tuple[str, str]] = None,
        limit: int = 10,
    ) -> str:
        """Inject relevant context into a prompt.

        Args:
            prompt: The original prompt.
            query: The query for context.
            source: Optional filter by source.
            time_filter: Optional tuple of (start_time, end_time) ISO strings.
            limit: Maximum number of results.

        Returns:
            The prompt with injected context.
        """
        context = self.get_context(
            query=query,
            source=source,
            time_filter=time_filter,
            limit=limit,
        )

        if not context:
            return prompt

        return f"""
{context}

---

Original Prompt:
{prompt}
"""

    def _chunk_text(self, text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
        """Split text into chunks with overlap.

        Args:
            text: The text to chunk.
            chunk_size: Maximum size of each chunk.
            chunk_overlap: Overlap between chunks.

        Returns:
            List of text chunks.
        """
        if len(text) <= chunk_size:
            return [text]

        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk)
            start = end - chunk_overlap

        return chunks

    def get_stats(self) -> Dict[str, Any]:
        """Get memory agent statistics.

        Returns:
            Dictionary with statistics.
        """
        return {
            "store": self.store.get_stats(),
            "embedder": self.embedder.stats(),
        }