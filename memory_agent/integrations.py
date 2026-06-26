"""Integration hooks for the Memory Agent.

Provides hooks for OpenHands, OpenWebUI, and infrabot integrations.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from memory_agent.core import MemoryAgent, MemoryCapture

class OpenHandsHook:
    """Hook for OpenHands integration."""

    def __init__(self, agent: MemoryAgent):
        self.agent = agent

    def record_conversation(self, content: str, metadata: Optional[Dict[str, Any]] = None):
        """Record a conversation event from OpenHands."""
        capture = MemoryCapture(
            content=content,
            source="openhands",
            metadata=metadata,
        )
        self.agent.capture(capture)

    def record_command(self, command: str, output: str, metadata: Optional[Dict[str, Any]] = None):
        """Record a command execution event from OpenHands."""
        content = f"Command: {command}\nOutput: {output}"
        capture = MemoryCapture(
            content=content,
            source="command",
            metadata=metadata,
        )
        self.agent.capture(capture)

    def record_environment(self, description: str, metadata: Optional[Dict[str, Any]] = None):
        """Record an environment state from OpenHands."""
        capture = MemoryCapture(
            content=description,
            source="environment",
            metadata=metadata,
        )
        self.agent.capture(capture)

class OpenWebUIHook:
    """Hook for OpenWebUI integration."""

    def __init__(self, agent: MemoryAgent):
        self.agent = agent

    def record_conversation(self, content: str, metadata: Optional[Dict[str, Any]] = None):
        """Record a conversation event from OpenWebUI."""
        capture = MemoryCapture(
            content=content,
            source="openwebui",
            metadata=metadata,
        )
        self.agent.capture(capture)

class InfrabotHook:
    """Hook for infrabot integration."""

    def __init__(self, agent: MemoryAgent):
        self.agent = agent

    def record_conversation(self, content: str, metadata: Optional[Dict[str, Any]] = None):
        """Record a conversation event from infrabot."""
        capture = MemoryCapture(
            content=content,
            source="infrabot",
            metadata=metadata,
        )
        self.agent.capture(capture)