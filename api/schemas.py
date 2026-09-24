from pydantic import BaseModel, Field

class AudioResult(BaseModel):
    label: str
    confidence: float = Field(ge=0.0, le=1.0)

class AnalysisResponse(BaseModel):
    filename: str
    prediction: str
    confidence: float = Field(ge=0.0, le=1.0)
    report: str