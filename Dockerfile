FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (cached layer)
COPY pyproject.toml .
RUN pip install --no-cache-dir -e ".[dev]"

# Copy application code
COPY memory_agent/ memory_agent/
COPY tests/ tests/

# Set environment variables
ENV QDRANT_HOST=127.0.0.1
ENV QDRANT_PORT=6333
ENV LLM_BASE_URL=http://192.168.20.116:4000
ENV LLM_MODEL=gpt-4o-mini
ENV EMBEDDING_MODEL=text-embedding-3-small
ENV MEMORY_AGENT_PORT=8000

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3   CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["memory-agent"]
