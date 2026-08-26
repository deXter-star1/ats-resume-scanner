"""
API-boundary schemas.

Deliberately thin. The core engine speaks dataclasses; these exist only to
validate incoming requests and to give FastAPI enough type information to
generate useful OpenAPI docs. Responses are returned as plain dicts produced by
ATSReport.to_dict(), because mirroring the entire nested report in Pydantic
would be a second source of truth that silently drifts from models.py.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------
# Requests
# --------------------------------------------------------------------------

class JDAnalyzeRequest(BaseModel):
    jd_text: str = Field(..., min_length=20,
                         description="Raw job description text.")


class TextScoreRequest(BaseModel):
    """Score without a file upload. Convenient for testing and integrations."""
    resume_text: str = Field(..., min_length=50)
    jd_text: str = Field(..., min_length=20)
    use_llm: bool = Field(False,
                          description="Rewrite recommendation prose via LLM if a key is configured.")
    save: bool = Field(True, description="Persist this analysis to history.")


class SkillGapRequest(BaseModel):
    resume_text: str = Field(..., min_length=50)
    jd_text: str = Field(..., min_length=20)


# --------------------------------------------------------------------------
# Responses
# --------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    version: str
    taxonomy_skills: int
    semantic_backend: str
    llm_configured: bool


class ScoreSummary(BaseModel):
    overall_score: float
    verdict: str
    skills_match_score: float
    experience_match_score: float
    education_match_score: float
    keyword_match_score: float
    semantic_similarity_score: float


class AnalysisEnvelope(BaseModel):
    analysis_id: str | None = None
    saved: bool = False
    warnings: list[str] = Field(default_factory=list)
    report: dict[str, Any]


class HistoryResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[dict[str, Any]]


class ErrorResponse(BaseModel):
    detail: str
