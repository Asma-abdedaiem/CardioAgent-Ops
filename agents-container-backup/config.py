# agents/config.py
import os

MOCK_LLM = os.getenv("MOCK_LLM", "false").lower() == "true"

AUDIO_URL  = os.getenv("AUDIO_URL", "http://localhost:8001")  # FIXED: Python uses # for comments; the old // text caused a syntax error.
VECTOR_URL = os.getenv("VECTOR_DB_URL",    "http://localhost:6333")
LLM_URL    = os.getenv("LLM_SERVER_URL",   "http://localhost:11434")
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "")
LLM_MODEL  = os.getenv("LLM_MODEL", "cardio-llm")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")  # same as indexing!
COLLECTION = "esc_guidelines"
TOP_K = 4
MIN_SCORE = 0.3
