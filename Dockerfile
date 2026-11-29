FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed \
    QDRANT_PATH=/data/qdrant

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the embedding model into the image so containers start without downloading it
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('${EMBEDDING_MODEL}')"

COPY docpilot ./docpilot
COPY api.py app.py ingest.py mcp_server.py ./
COPY sample_docs ./sample_docs

RUN useradd --create-home --uid 1000 docpilot \
    && mkdir -p /data && chown -R docpilot /data /opt/fastembed
USER docpilot
VOLUME /data

EXPOSE 8000 8001 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)" || exit 1

# Default: the REST API. Override the command to run the MCP server or the Streamlit UI (see docker-compose.yml).
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
