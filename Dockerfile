FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# System libraries needed for faiss-cpu / scikit-learn OpenMP and container healthcheck
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first for better layer caching
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements.txt

# Copy application source, knowledge base, and scripts
COPY app ./app
COPY data ./data
COPY scripts ./scripts

# Create writable directories for runtime storage & model artifacts
RUN mkdir -p /app/storage /app/artifacts

# Default database location inside container storage volume
ENV DATABASE_URL=sqlite:////app/storage/support_platform.db

# Pre-train intent router and build FAISS index (falls back cleanly if offline)
RUN python scripts/seed_and_train.py

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD curl -f http://127.0.0.1:8000/api/v1/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
