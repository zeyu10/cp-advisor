FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/app/data \
    MODEL_DIR=/app/models \
    INSIGHTS_DIR=/app/data/insights \
    REPORTS_DIR=/app/data/reports \
    FASTEMBED_CACHE_PATH=/opt/fastembed_cache \
    EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

RUN python -c "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/all-MiniLM-L6-v2', cache_dir='/opt/fastembed_cache'); print('embedding model cached')"

COPY backend /app/backend
COPY models /app/models
COPY data/processed/chunks.jsonl /app/data/processed/chunks.jsonl
COPY data/processed/documents_index.json /app/data/processed/documents_index.json
COPY data/processed/user_profiles.json /app/data/processed/user_profiles.json
COPY data/processed/problem_catalog.csv /app/data/processed/problem_catalog.csv
COPY data/insights /app/data/insights
COPY data/eval /app/data/eval

RUN mkdir -p /app/data/qdrant_local /app/data/reports

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
