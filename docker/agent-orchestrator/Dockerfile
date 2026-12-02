# docker/agent-orchestrator/Dockerfile
FROM python:3.10-slim AS builder
WORKDIR /app
COPY requirements/agent-orchestrator.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install --prefer-binary --prefix=/install -r agent-orchestrator.txt
FROM python:3.10-slim
COPY --from=builder /install /usr/local
WORKDIR /app
COPY agents/ ./agents/
COPY rag_engine/ ./rag_engine/  
EXPOSE 8002
CMD ["uvicorn", "agents.main:app", "--host", "0.0.0.0", "--port", "8002"]
