
# syntax=docker/dockerfile:1

FROM python:3.11-slim

ENV PIP_DEFAULT_TIMEOUT=300 \
    PIP_RETRIES=10

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install \
    mlflow==2.22.0 \
    "sqlalchemy>=2.0.40,<2.1"

WORKDIR /mlflow

EXPOSE 5000

CMD ["mlflow", "server", \
     "--host", "0.0.0.0", \
     "--port", "5000", \
     "--backend-store-uri", "sqlite:////mlflow/mlflow.db", \
     "--artifacts-destination", "/mlflow/artifacts", \
     "--serve-artifacts"]
