# Nexora Enterprise RAG: one image for the API, the UI, or both (see docker/entrypoint.sh).
#
#   docker build -t nexora-rag .                              # models download on first start
#   docker build -t nexora-rag --build-arg PRELOAD_MODELS=1 . # models baked in (hosts without volumes)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models \
    QDRANT_PATH=/data/qdrant \
    USERS_FILE=/data/users.json \
    RETRIEVAL_CONFIG=F \
    AGENT_RETRIEVAL_CONFIG=F \
    WARMUP=1 \
    NEXORA_API_URL=http://localhost:8000

WORKDIR /app

# CPU-only torch first, from PyTorch's CPU index: the default PyPI wheel bundles CUDA (~2.5 GB more).
# sentence-transformers then finds torch already installed and doesn't pull the CUDA build.
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
 && grep -vE '^(pytest|reportlab)' requirements.txt > requirements-runtime.txt \
 && pip install -r requirements-runtime.txt

# Non-root user with uid 1000 (what Hugging Face Spaces runs as)
RUN useradd --create-home --uid 1000 nexora \
 && mkdir -p /data /models && chown -R nexora:nexora /data /models /app
USER nexora

COPY --chown=nexora:nexora app ./app
COPY --chown=nexora:nexora scripts ./scripts
COPY --chown=nexora:nexora data ./data
COPY --chown=nexora:nexora docker ./docker

ARG PRELOAD_MODELS=0
RUN if [ "$PRELOAD_MODELS" = "1" ]; then python docker/preload_models.py; fi

EXPOSE 8000 8501
ENTRYPOINT ["sh", "docker/entrypoint.sh"]
CMD ["all"]
