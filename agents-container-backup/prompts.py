# agents/prompts.py
import json
from agents.schemas import CardioReport

SYSTEM = (
    "You are a cardiology decision-support assistant. "
    "Use ONLY the guideline excerpts provided. Cite excerpts by their number. "
    "If the excerpts do not support an answer, say so. "
    "If the recording is inconclusive, never present a diagnosis as certain. "
    "Respond with JSON only, matching this schema:\n"
    + json.dumps(CardioReport.model_json_schema())
)

def build_prompt(audio_result: dict, chunks: list, user_prompt: str | None) -> str:
    if chunks:
        excerpts = "\n".join(
            f"[{i}] ({c['source']}, p.{c['page']}) {c['text']}"
            for i, c in enumerate(chunks, start=1))
    else:
        excerpts = "No guideline excerpt was found. State that no guideline support is available."
    return (
        f"{SYSTEM}\n\n"
        f"AUDIO FINDING: {audio_result['label']} (confidence {audio_result['confidence']:.2f})\n\n"
        f"GUIDELINE EXCERPTS:\n{excerpts}\n\n"
        f"USER QUESTION: {user_prompt or 'Provide a general assessment.'}"
    )