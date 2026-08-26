"""
Pipeline orchestration: bytes in, complete ATSReport out.

Everything the API layer needs is behind analyze(). Keeping orchestration here
rather than in the route handlers means the whole system is testable without
starting a web server, which is what makes the 50-case evaluation harness cheap
to run.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .categories import recommend_categories
from .embeddings import semantic_match
from .ingestion import ingest_bytes, normalize_text
from .jd_parser import parse_jd
from .matcher import bucket_matches, match_keywords, match_skills
from .models import ATSReport, ParsedJD, ParsedResume
from .quality import analyze_quality
from .recommender import build_assessment, build_recommendations, enrich_recommendations
from .resume_parser import parse_resume
from .scoring import build_report


@dataclass
class AnalysisResult:
    report: ATSReport
    resume: ParsedResume
    jd: ParsedJD
    warnings: list[str] = field(default_factory=list)


def analyze(
    resume_bytes: bytes,
    filename: str,
    jd_text: str,
    *,
    use_llm: bool = False,
    prefer_transformer: bool = True,
) -> AnalysisResult:
    """Full pipeline from an uploaded file plus a job description."""
    ingested = ingest_bytes(resume_bytes, filename)
    resume = parse_resume(ingested.text, ingested.source_format)
    return analyze_parsed(
        resume, jd_text, warnings=list(ingested.warnings),
        use_llm=use_llm, prefer_transformer=prefer_transformer,
    )


def analyze_text(
    resume_text: str, jd_text: str, *, use_llm: bool = False,
    prefer_transformer: bool = True,
) -> AnalysisResult:
    """Same pipeline for plain text input. Used heavily by the eval harness."""
    resume = parse_resume(normalize_text(resume_text), "txt")
    return analyze_parsed(
        resume, jd_text, use_llm=use_llm, prefer_transformer=prefer_transformer,
    )


def analyze_parsed(
    resume: ParsedResume,
    jd_text: str,
    *,
    warnings: list[str] | None = None,
    use_llm: bool = False,
    prefer_transformer: bool = True,
) -> AnalysisResult:
    jd = parse_jd(jd_text)

    matches = match_skills(resume, jd)
    buckets = bucket_matches(matches)
    keyword_result = match_keywords(resume, jd)
    semantic_result = semantic_match(resume, jd, prefer_transformer=prefer_transformer)

    report = build_report(resume, jd, matches, buckets, keyword_result, semantic_result)

    report.quality = analyze_quality(resume)
    report.job_categories = recommend_categories(resume)
    report.recommendations = build_recommendations(resume, jd, report, report.quality)

    if use_llm:
        report.recommendations = enrich_recommendations(report.recommendations)

    report.overall_assessment = build_assessment(resume, jd, report, report.quality)
    report.analysis_id = str(uuid.uuid4())
    report.created_at = datetime.now(timezone.utc).isoformat()

    all_warnings = list(warnings or [])
    all_warnings.extend(report.quality.issues[:0])   # placeholder for future merges

    return AnalysisResult(report=report, resume=resume, jd=jd, warnings=all_warnings)
