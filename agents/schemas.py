# agents/schemas.py
from typing import TypedDict, Optional, Literal
from pydantic import BaseModel, Field

class State(TypedDict, total=False):
    wav_bytes: bytes
    user_prompt: str
    audio_result: dict
    retrieved_chunks: list
    raw_llm_output: str
    final_report: dict
    error: str

class CardioReport(BaseModel):
    audio_finding: Literal["normal", "abnormal", "inconclusive"]
    confidence: float = Field(ge=0, le=1)
    summary: str = Field(min_length=20)
    recommendations: list[str]
    cited_sources: list[int]      # 1-based numbers of the excerpts used
    limitations: str