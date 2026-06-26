"""Embedding engine for the Memory Agent.

Uses LiteLLM to generate vector embeddings for text content.
"""

from __future__ import annotations

from typing import List, Optional

from memory_agent.config import LLMConfig

try:
    import litellm
    LITELLM_AVAILABLE = True
except ImportError:
    LITELLM_AVAILABLE = False

class EmbeddingEngine:
    """Generates embeddings using LiteLLM."""

    def __init__(self, config: LLMConfig):
        self.config = config
        if not LITELLM_AVAILABLE:
            raise ImportError("litellm is required for embeddings")

    def embed(self, text: str) -> List[float]:
        """Generate an embedding for a single text.

        Args:
            text: The text to embed.

        Returns:
            The embedding vector.
        """
        try:
            response = litellm.embedding(
                model=self.config.embedding_model,
                input=text,
                api_base=self.config.base_url,
                api_key=self.config.api_key,
            )
            return response.data[0].embedding
        except Exception:
            # Fallback: return zero vector
            return [0.0] * 1536

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts.

        Args:
            texts: The texts to embed.

        Returns:
            List of embedding vectors.
        """
        try:
            response = litellm.embedding(
                model=self.config.embedding_model,
                input=texts,
                api_base=self.config.base_url,
                api_key=self.config.api_key,
            )
            return [item.embedding for item in response.data]
        except Exception:
            # Fallback: return zero vectors
            return [[0.0] * 1536 for _ in texts]

    def stats(self) -> dict:
        """Return embedding engine statistics."""
        return {
            "model": self.config.embedding_model,
            "available": LITELLM_AVAILABLE,
        }