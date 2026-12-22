"""Runtime settings for the agent orchestrator, read from environment variables."""
import os

# Service endpoints (docker-compose sets the in-network URLs)
AUDIO_URL = os.getenv("AUDIO_ENGINE_URL", "http://localhost:8001")
VECTOR_URL = os.getenv("VECTOR_DB_URL", "http://localhost:6333")
LLM_URL = os.getenv("LLM_SERVER_URL", "http://localhost:11434")
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "")

# LLM
MOCK_LLM = os.getenv("MOCK_LLM", "false").lower() == "true"
LLM_MODEL = os.getenv("LLM_MODEL", "cardio-llm")
LLM_NUM_PREDICT = int(os.getenv("LLM_NUM_PREDICT", "512"))
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "180"))

# Retrieval (the embedding model must be the one used to build the index)
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")
COLLECTION = "esc_guidelines"
TOP_K = 4
MIN_SCORE = 0.3
