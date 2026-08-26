"""
API routes.

Endpoint map (matches the assignment's required surface):
    POST /api/resume/upload      upload + parse a resume, no JD needed
    POST /api/jd/analyze         parse a job description on its own
    POST /api/ats/score          full analysis from an uploaded file + JD
    POST /api/ats/score-text     full analysis from raw text (no file)
    POST /api/skills/gap         skill gap only
    POST /api/recommendations    recommendations + assessment only
    GET  /api/history            paginated analysis history
    GET  /api/history/{id}       one stored analysis
    DEL  /api/history/{id}       delete one
    GET  /api/stats              cross-analysis aggregates
    GET  /api/health             liveness + configuration
    GET  /api/taxonomy/skills    the skill vocabulary the scanner recognizes
"""
from __future__ import annotations

import os

import uuid

from fastapi import APIRouter, Cookie, File, Form, HTTPException, Query, Response, UploadFile

from ..core.ingestion import SUPPORTED, ingest_bytes
from ..core.jd_parser import parse_jd
from ..core.pipeline import analyze, analyze_text
from ..core.resume_parser import parse_resume
from ..core.taxonomy import get_taxonomy
from ..db import store
from .schemas import (
    AnalysisEnvelope,
    HealthResponse,
    HistoryResponse,
    JDAnalyzeRequest,
    SkillGapRequest,
    TextScoreRequest,
)

router = APIRouter(prefix="/api")

MAX_UPLOAD_BYTES = 5 * 1024 * 1024          # 5 MB
VERSION = "1.1.0"
SESSION_COOKIE = "ats_sid"
SESSION_MAX_AGE = 60 * 60 * 24 * 30         # 30 days


def _session(response: Response, ats_sid: str | None) -> str:
    """
    Return this visitor's session id, minting one if absent.

    Analysis history is scoped to this value. The tool is reachable on a public
    URL, and without scoping every visitor would see every other visitor's scans
    -- candidate names, scores and job titles. The id is an opaque UUID: it
    identifies a browser, not a person, and carries no personal data.
    """
    if ats_sid:
        return ats_sid
    new_id = str(uuid.uuid4())
    response.set_cookie(
        SESSION_COOKIE, new_id,
        max_age=SESSION_MAX_AGE, httponly=True, samesite="lax",
    )
    return new_id


# --------------------------------------------------------------------------
# Health / metadata
# --------------------------------------------------------------------------

@router.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    from ..core.embeddings import get_backend

    return HealthResponse(
        status="ok",
        version=VERSION,
        taxonomy_skills=len(get_taxonomy().skills),
        semantic_backend=get_backend().name,
        llm_configured=bool(os.getenv("GEMINI_API_KEY")),
    )


@router.get("/taxonomy/skills", tags=["meta"])
def taxonomy_skills() -> dict:
    """The vocabulary the scanner can recognize. Useful for debugging a low score."""
    tax = get_taxonomy()
    by_category: dict[str, list[str]] = {}
    for sid, skill in tax.skills.items():
        by_category.setdefault(skill.category, []).append(skill.name)
    return {
        "version": tax.version,
        "total": len(tax.skills),
        "by_category": {k: sorted(v) for k, v in sorted(by_category.items())},
    }


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------

async def _read_upload(file: UploadFile) -> bytes:
    """Read with a size cap. Streaming guards against a memory-exhaustion upload."""
    suffix = os.path.splitext(file.filename or "")[1].lower()
    if suffix not in SUPPORTED:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED)}",
        )

    chunks, total = [], 0
    while chunk := await file.read(64 * 1024):
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)}MB limit.",
            )
        chunks.append(chunk)

    if total == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return b"".join(chunks)


@router.post("/resume/upload", tags=["parsing"])
async def upload_resume(file: UploadFile = File(...)) -> dict:
    """Parse a resume without scoring it. Shows exactly what the parser extracted."""
    data = await _read_upload(file)
    ingested = ingest_bytes(data, file.filename or "resume.txt")
    resume = parse_resume(ingested.text, ingested.source_format)

    return {
        "filename": file.filename,
        "source_format": ingested.source_format,
        "pages": ingested.pages,
        "warnings": ingested.warnings,
        "parsed": resume.to_dict(),
    }


@router.post("/jd/analyze", tags=["parsing"])
def analyze_jd(payload: JDAnalyzeRequest) -> dict:
    """Parse a job description into required/preferred skills and requirements."""
    jd = parse_jd(payload.jd_text)
    return {
        "title": jd.title,
        "required_skills": [
            {"skill_id": s.skill_id, "name": get_taxonomy().display(s.skill_id),
             "surface": s.surface}
            for s in jd.required_skills
        ],
        "preferred_skills": [
            {"skill_id": s.skill_id, "name": get_taxonomy().display(s.skill_id),
             "surface": s.surface}
            for s in jd.preferred_skills
        ],
        "min_experience_months": jd.min_experience_months,
        "max_experience_months": jd.max_experience_months,
        "min_education": jd.min_education.name,
        "keywords": jd.keywords,
        "sections_detected": sorted(jd.sections.keys()),
    }


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

@router.post("/ats/score", response_model=AnalysisEnvelope, tags=["scoring"])
async def ats_score(
    response: Response,
    file: UploadFile = File(...),
    # Form, not Query: a real job description is 2-6KB and would exceed the
    # practical URL length limit as a query string.
    jd_text: str = Form(..., min_length=20, description="Job description text."),
    use_llm: bool = Form(False),
    save: bool = Form(True),
    ats_sid: str | None = Cookie(default=None),
) -> AnalysisEnvelope:
    """Full ATS analysis: upload a resume file, supply a JD, get the report."""
    session_id = _session(response, ats_sid)
    data = await _read_upload(file)

    try:
        result = analyze(data, file.filename or "resume.txt", jd_text, use_llm=use_llm)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    analysis_id = None
    if save:
        analysis_id = store.save_analysis(
            result, resume_filename=file.filename, session_id=session_id)

    return AnalysisEnvelope(
        analysis_id=analysis_id or result.report.analysis_id,
        saved=save,
        warnings=result.warnings,
        report=result.report.to_dict(),
    )


@router.post("/ats/score-text", response_model=AnalysisEnvelope, tags=["scoring"])
def ats_score_text(
    payload: TextScoreRequest,
    response: Response,
    ats_sid: str | None = Cookie(default=None),
) -> AnalysisEnvelope:
    """Same analysis from raw text. Avoids multipart when integrating."""
    session_id = _session(response, ats_sid)
    result = analyze_text(payload.resume_text, payload.jd_text, use_llm=payload.use_llm)

    analysis_id = None
    if payload.save:
        analysis_id = store.save_analysis(
            result, resume_filename=None, session_id=session_id)

    return AnalysisEnvelope(
        analysis_id=analysis_id or result.report.analysis_id,
        saved=payload.save,
        warnings=result.warnings,
        report=result.report.to_dict(),
    )


@router.post("/skills/gap", tags=["scoring"])
def skills_gap(payload: SkillGapRequest) -> dict:
    """Skill gap only. Cheaper than a full score when that is all you need."""
    result = analyze_text(payload.resume_text, payload.jd_text)
    report = result.report

    return {
        "skills_match_score": report.skills_match_score,
        "matched_skills": [_skill_dict(m) for m in report.matched_skills],
        "partially_matched_skills": [_skill_dict(m) for m in report.partially_matched_skills],
        "missing_skills": [_skill_dict(m) for m in report.missing_skills],
        "missing_keywords": report.missing_keywords,
        "job_categories": [
            {"category": c.category, "confidence": c.confidence,
             "matched_signals": c.matched_signals}
            for c in report.job_categories
        ],
    }


@router.post("/recommendations", tags=["scoring"])
def recommendations(payload: TextScoreRequest) -> dict:
    """Recommendations and overall assessment only."""
    result = analyze_text(payload.resume_text, payload.jd_text, use_llm=payload.use_llm)
    report = result.report

    return {
        "overall_score": report.overall_score,
        "verdict": report.verdict,
        "overall_assessment": report.overall_assessment,
        "recommendations": [
            {"category": r.category, "priority": r.priority, "issue": r.issue,
             "action": r.action, "example": r.example}
            for r in report.recommendations
        ],
        "quality": report.quality.__dict__ | {"overall": report.quality.overall},
    }


# --------------------------------------------------------------------------
# History
# --------------------------------------------------------------------------

@router.get("/history", response_model=HistoryResponse, tags=["history"])
def history(
    response: Response,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    candidate_email: str | None = Query(None),
    min_score: float | None = Query(None, ge=0, le=100),
    ats_sid: str | None = Cookie(default=None),
) -> HistoryResponse:
    """History for this browser session only."""
    session_id = _session(response, ats_sid)
    data = store.list_analyses(
        limit=limit, offset=offset,
        candidate_email=candidate_email, min_score=min_score,
        session_id=session_id,
    )
    return HistoryResponse(**data)


@router.get("/history/{analysis_id}", tags=["history"])
def history_detail(
    analysis_id: str,
    response: Response,
    ats_sid: str | None = Cookie(default=None),
) -> dict:
    record = store.get_analysis(analysis_id, session_id=_session(response, ats_sid))
    if record is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return record


@router.delete("/history/{analysis_id}", tags=["history"])
def history_delete(
    analysis_id: str,
    response: Response,
    ats_sid: str | None = Cookie(default=None),
) -> dict:
    if not store.delete_analysis(analysis_id, session_id=_session(response, ats_sid)):
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return {"deleted": True, "analysis_id": analysis_id}


@router.get("/stats", tags=["history"])
def stats() -> dict:
    return store.aggregate_stats()


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _skill_dict(match) -> dict:
    return {
        "skill_id": match.skill_id,
        "name": match.display,
        "importance": match.importance.value,
        "match_type": match.match_type.value,
        "credit": match.credit,
        "evidence": match.evidence,
        "note": match.note,
    }
