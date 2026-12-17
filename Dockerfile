# Dockerfile for Hugging Face Spaces (Docker SDK, port 7860) or Render
FROM python:3.11-slim

WORKDIR /app

# Create non-root user (required by Hugging Face Spaces)
RUN useradd -m -u 1000 user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ENVIRONMENT=production \
    PORT=7860

COPY requirements.txt requirements-ml.txt ./
ARG INSTALL_LOCAL_ML=false
RUN pip install --no-cache-dir --upgrade pip && \
    if [ "$INSTALL_LOCAL_ML" = "true" ]; then \
      pip install --no-cache-dir -r requirements-ml.txt; \
    else \
      pip install --no-cache-dir -r requirements.txt; \
    fi

COPY --chown=user:user app ./app
COPY --chown=user:user frontend ./frontend
COPY --chown=user:user .env.example ./.env.example

RUN mkdir -p /app/storage/documents /app/storage/qdrant_data && \
    chown -R user:user /app/storage

VOLUME ["/app/storage"]

USER user

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
