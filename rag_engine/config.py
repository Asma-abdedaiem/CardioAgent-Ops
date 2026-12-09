import os
from pathlib import Path

ROOT = Path(__file__).parent
DOCS_DIR = ROOT / "docs"

# INTEGRATION-POINT: inside docker-network the orchestrator must use http://vector-db:6333
QDRANT_URL = os.getenv("VECTOR_DB_URL", "http://localhost:6333")
COLLECTION = os.getenv("COLLECTION", "esc_guidelines")

# Same model for indexing AND querying. Change it here only.
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")
EMBED_DIM = 384
PASSAGE_PREFIX = "passage: "   # e5 models require these prefixes
QUERY_PREFIX = "query: "

CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", 220))   # ~400 tokens for French text
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 40))
MIN_CHUNK_WORDS = 25

TOP_K = 4
# e5 cosine scores cluster high (~0.7-0.9 even for weak matches).
# Leave at 0.0 until evaluate.py shows you a sensible cut-off.
SCORE_THRESHOLD = float(os.getenv("SCORE_THRESHOLD", 0.0))

# Pages are 1-indexed PDF pages. skip_pages removes covers, figures, references.
DOCS = [
    {
        "id": "atrial_fibrillation_2024",
        "file": "Atrial_Fibrillation_2024.pdf",
        "title": "2024 ESC Guidelines for the management of atrial fibrillation",
         "year": 2024,
        "doc_type": "clinical_guideline",
        "lang": "en",
        "skip_pages": [1, 2],
    },
    {
        "id": "chronic_coronary_syndromes_2024",
        "file": "coronary_syndromes_2024.pdf",
        "title": "2024 ESC Guidelines for the management of chronic coronary syndromes",
         "year": 2024,
        "doc_type": "clinical_guideline",
        "lang": "en",
        "skip_pages": [],
    },
    {
        "id": "heart_failure_2026",
        "file": "Heart_Failure_2026.pdf",
        "title": "2026 ESC Guidelines for the management of heart failure",
         "year": 2026,
        "doc_type": "clinical_guideline",
        "lang": "en",
        "skip_pages": [],
    },
    {
        "id": "hypertension_2024",
        "file": "Hypertension_2024.pdf",
        "title": "2024 ESC Guidelines for the management of elevated blood pressure and hypertension",
         "year": 2024,
        "doc_type": "clinical_guideline",
        "lang": "en",
        "skip_pages": [],
    },

]