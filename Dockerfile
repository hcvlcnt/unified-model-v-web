FROM node:22-slim AS frontend-build
WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_USE_LEGACY_KERAS=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    MODEL_DIR=/app/artifacts/v1 \
    HF_REPO_ID=cavalcant/unified-dns-classifier \
    PORT=8000

WORKDIR /app

FROM base AS train
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt
COPY src/ ./src/
ENTRYPOINT ["python", "-m", "src.train"]

FROM base AS serve
ARG HF_REPO_ID=cavalcant/unified-dns-classifier
ARG PRELOAD_HF_MODEL=true
ENV HF_REPO_ID=${HF_REPO_ID}

COPY requirements-serve.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-serve.txt
COPY src/ ./src/
COPY --from=frontend-build /frontend/dist ./frontend/dist

RUN mkdir -p /app/artifacts/v1 \
    && if [ "$PRELOAD_HF_MODEL" = "true" ]; then \
         python -m src.hub download --repo-id "$HF_REPO_ID" --artifacts-dir /app/artifacts/v1 || \
         echo "Skipping build-time preload (UnifiedPredictor will auto-download on startup)"; \
       fi \
    && chmod -R 777 /app/artifacts

EXPOSE 8000
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
