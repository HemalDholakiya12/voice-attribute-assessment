"""The /analyze response contract."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Attribute(BaseModel):
    prediction: str = "unknown"
    confidence: float = 0.0


class LanguageAttribute(Attribute):
    name: str = "unknown"


class AnalyzeResponse(BaseModel):
    contact_id: str
    gender: Attribute = Field(default_factory=Attribute)
    age_bracket: Attribute = Field(default_factory=Attribute)
    language: LanguageAttribute = Field(default_factory=LanguageAttribute)
    processing_ms: int = 0
    audio_quality: str = "insufficient"  # good | degraded | insufficient
