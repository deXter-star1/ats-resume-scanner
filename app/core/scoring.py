"""
Scoring engine: parsed inputs -> 0-100 ATS score with an explainable breakdown.

THE CENTRAL DESIGN RULE: no language model touches the score. Every number here
comes from weighted arithmetic over parsed facts. An LLM is asked to write prose
*about* these numbers later, but it never produces them.

The reason is measurable. The assignment requires ATS score consistency to be
evaluated, and a generative model asked to score the same resume three times
returns three different numbers. Deterministic arithmetic returns the same
number forever, and it can show its work -- which also satisfies the
"explainable breakdown" requirement for free.
"""
from __future__ import annotations

from .models import (
    ATSReport,
    EducationLevel,
    MatchType,
    ParsedJD,
    ParsedResume,
    ScoreComponent,
    SkillImportance,
    SkillMatch,
)

# --------------------------------------------------------------------------
# Weights. These sum to 1.0 and are the single place to tune overall behaviour.
# --------------------------------------------------------------------------

WEIGHTS = {
    "skills": 0.40,
    "semantic": 0.20,
    "keywords": 0.15,
    "experience": 0.15,
    "education": 0.10,
}

# A preferred skill is worth this fraction of a required skill.
PREFERRED_WEIGHT = 0.35

# Keyword coverage calibration: real resumes rarely echo more than ~60% of a
# JD's phrasing, so 60% coverage is treated as full marks. Without this the
# keyword component would sit near zero for every candidate and stop
# discriminating between them.
KEYWORD_FULL_CREDIT = 0.60

VERDICT_BANDS = [
    (80.0, "Strong Match"),
    (65.0, "Good Match"),
    (50.0, "Moderate Match"),
    (35.0, "Weak Match"),
    (0.0, "Poor Match"),
]

# Domain relevance gate.
#
# Experience and education are pass/fail bars: a candidate who clears them
# scores 100 on both regardless of whether they can do the job. Together those
# are 25% of the weight, so before this gate a frontend developer scored 55.8
# on average against DevOps postings purely for holding a degree and having
# worked somewhere. That is a misleading number to show a job seeker.
#
# When neither skills nor semantic similarity clears RELEVANCE_FLOOR, the
# candidate has not demonstrated domain fit at all, and the overall score is
# capped. The cap is disclosed in the breakdown rather than applied silently.
RELEVANCE_FLOOR = 30.0
RELEVANCE_CAP = 42.0

EDUCATION_LABELS = {
    EducationLevel.NONE: "No specific requirement",
    EducationLevel.HIGH_SCHOOL: "High school",
    EducationLevel.DIPLOMA: "Diploma",
    EducationLevel.BACHELORS: "Bachelor's",
    EducationLevel.MASTERS: "Master's",
    EducationLevel.DOCTORATE: "Doctorate",
}


# ==========================================================================
# Component scores
# ==========================================================================

def score_skills(matches: list[SkillMatch]) -> ScoreComponent:
    """
    Weighted partial credit across all JD skills.

    score = sum(credit_i * weight_i) / sum(weight_i) * 100

    where weight is 1.0 for required and 0.35 for preferred, and credit comes
    from the matcher's relation resolution (1.00 exact down to ~0.09 for a
    distant ancestor).
    """
    if not matches:
        return ScoreComponent(
            name="Skills Match", raw_score=0.0, weight=WEIGHTS["skills"],
            weighted_score=0.0,
            explanation="The job description listed no recognizable skills.",
            details={"total_skills": 0},
        )

    earned = 0.0
    possible = 0.0
    req_total = req_earned = 0.0
    pref_total = pref_earned = 0.0

    for m in matches:
        w = 1.0 if m.importance is SkillImportance.REQUIRED else PREFERRED_WEIGHT
        earned += m.credit * w
        possible += w
        if m.importance is SkillImportance.REQUIRED:
            req_total += 1
            req_earned += m.credit
        else:
            pref_total += 1
            pref_earned += m.credit

    raw = (earned / possible * 100.0) if possible else 0.0

    n_exact = sum(1 for m in matches if m.match_type is MatchType.EXACT)
    n_partial = sum(1 for m in matches
                    if m.match_type in (MatchType.CHILD, MatchType.PARENT, MatchType.SIBLING))
    n_missing = sum(1 for m in matches if m.match_type is MatchType.MISSING)

    return ScoreComponent(
        name="Skills Match",
        raw_score=round(raw, 2),
        weight=WEIGHTS["skills"],
        weighted_score=round(raw * WEIGHTS["skills"], 2),
        explanation=(
            f"{n_exact} of {len(matches)} skills matched exactly, {n_partial} matched "
            f"partially through related technologies, {n_missing} had no evidence. "
            f"Required skills carry full weight; preferred skills carry "
            f"{PREFERRED_WEIGHT:.0%}."
        ),
        details={
            "exact": n_exact,
            "partial": n_partial,
            "missing": n_missing,
            "required_count": int(req_total),
            "required_avg_credit": round(req_earned / req_total, 3) if req_total else 0.0,
            "preferred_count": int(pref_total),
            "preferred_avg_credit": round(pref_earned / pref_total, 3) if pref_total else 0.0,
            "credit_earned": round(earned, 3),
            "credit_possible": round(possible, 3),
        },
    )


def score_experience(resume: ParsedResume, jd: ParsedJD) -> ScoreComponent:
    """
    Candidate months against the JD's minimum.

    Two deliberate adjustments:
      - Shortfall is scored on a square-root curve, not linearly. Someone with
        18 of 24 required months is much closer to ready than a linear 75%
        suggests, and ATS filters that hard-cut on years are the exact failure
        mode this tool is meant to expose.
      - Substantial projects grant limited credit when formal experience is
        short. A fresher with three shipped projects is not equivalent to
        someone with zero, and every candidate this tool targets is in that
        position.
    """
    actual = resume.total_experience_months
    required = jd.min_experience_months

    project_credit = min(6, 2 * len([p for p in resume.projects if len(p.description) > 40]))
    effective = actual + (project_credit if actual < required else 0)

    if required <= 0:
        raw = 100.0
        if jd.max_experience_months:
            explanation = (
                f"Entry-level posting (up to "
                f"{_fmt_months(jd.max_experience_months)}); no minimum required. "
                f"{_describe_candidate_experience(actual)}"
            )
        else:
            explanation = (
                f"No minimum experience stated. "
                f"{_describe_candidate_experience(actual)}"
            )
    elif effective >= required:
        raw = 100.0
        note = ""
        if actual < required <= effective:
            note = (f" (includes {project_credit} months of credit for "
                    f"substantial project work)")
        explanation = (
            f"Candidate has {_fmt_months(actual)} against a {_fmt_months(required)} "
            f"minimum{note}."
        )
    else:
        ratio = effective / required
        raw = round((ratio ** 0.5) * 100.0, 2)
        explanation = (
            f"Candidate has {_fmt_months(actual)} against a {_fmt_months(required)} "
            f"minimum, a shortfall of {_fmt_months(required - actual)}."
        )

    if jd.max_experience_months and actual > jd.max_experience_months * 1.5:
        raw = min(raw, 85.0)
        explanation += (
            f" Experience exceeds the stated {_fmt_months(jd.max_experience_months)} "
            f"ceiling, which can read as overqualified for this posting."
        )

    return ScoreComponent(
        name="Experience Match",
        raw_score=round(raw, 2),
        weight=WEIGHTS["experience"],
        weighted_score=round(raw * WEIGHTS["experience"], 2),
        explanation=explanation,
        details={
            "candidate_months": actual,
            "required_min_months": required,
            "required_max_months": jd.max_experience_months,
            "project_credit_months": project_credit if actual < required else 0,
            "roles_found": len(resume.experience),
            "internships": sum(1 for e in resume.experience if e.is_internship),
        },
    )


def score_education(resume: ParsedResume, jd: ParsedJD) -> ScoreComponent:
    """Ordinal comparison; one level short is a near miss, two is a real gap."""
    have = resume.highest_education
    need = jd.min_education

    if need is EducationLevel.NONE:
        raw = 100.0
        explanation = (
            f"No degree requirement stated. Candidate holds: "
            f"{EDUCATION_LABELS[have]}."
        )
    elif have.value >= need.value:
        raw = 100.0
        explanation = (
            f"Candidate's {EDUCATION_LABELS[have]} meets the "
            f"{EDUCATION_LABELS[need]} requirement."
        )
    else:
        gap = need.value - have.value
        raw = {1: 60.0, 2: 30.0}.get(gap, 10.0)
        explanation = (
            f"Requirement is {EDUCATION_LABELS[need]}; resume shows "
            f"{EDUCATION_LABELS[have]}. Gap of {gap} level(s)."
        )
        if have is EducationLevel.NONE:
            explanation += (
                " No degree was detected at all -- if you hold one, it may be "
                "formatted in a way the parser could not read."
            )

    return ScoreComponent(
        name="Education Match",
        raw_score=round(raw, 2),
        weight=WEIGHTS["education"],
        weighted_score=round(raw * WEIGHTS["education"], 2),
        explanation=explanation,
        details={
            "candidate_level": have.name,
            "required_level": need.name,
            "entries_found": len(resume.education),
        },
    )


def score_keywords(present: list[str], missing: list[str], coverage: float) -> ScoreComponent:
    """Coverage against the calibrated full-credit threshold."""
    total = len(present) + len(missing)
    raw = min(100.0, (coverage / KEYWORD_FULL_CREDIT) * 100.0) if total else 100.0

    return ScoreComponent(
        name="Keyword Match",
        raw_score=round(raw, 2),
        weight=WEIGHTS["keywords"],
        weighted_score=round(raw * WEIGHTS["keywords"], 2),
        explanation=(
            f"{len(present)} of {total} job-description keywords appear in the resume "
            f"({coverage:.0%} coverage). {KEYWORD_FULL_CREDIT:.0%} coverage is treated "
            f"as full credit, since resumes rarely echo a posting's exact phrasing."
        ) if total else "The job description contained no distinctive keywords to match.",
        details={
            "matched_count": len(present),
            "total_keywords": total,
            "raw_coverage": round(coverage, 4),
            "full_credit_threshold": KEYWORD_FULL_CREDIT,
        },
    )


def score_semantic(semantic_result) -> ScoreComponent:
    """Pass through the calibrated semantic score with its provenance."""
    covered = sum(1 for c in semantic_result.coverage if c.covered)
    total = len(semantic_result.coverage)

    return ScoreComponent(
        name="Semantic Similarity",
        raw_score=round(semantic_result.score, 2),
        weight=WEIGHTS["semantic"],
        weighted_score=round(semantic_result.score * WEIGHTS["semantic"], 2),
        explanation=(
            f"Each job requirement was matched against its best-covering resume "
            f"passage using {semantic_result.backend}. {covered} of {total} "
            f"requirements had supporting evidence. This measures meaning rather "
            f"than exact wording, so a resume can score here without repeating "
            f"the posting's vocabulary."
        ),
        details={
            "backend": semantic_result.backend,
            "raw_mean_similarity": semantic_result.raw_mean_similarity,
            "requirements_covered": covered,
            "requirements_total": total,
        },
    )


# ==========================================================================
# Aggregation
# ==========================================================================

def compute_overall(components: list[ScoreComponent]) -> float:
    """Weighted sum, renormalized so the total is 0-100 even if weights drift."""
    total_weight = sum(c.weight for c in components)
    if total_weight <= 0:
        return 0.0
    return round(sum(c.weighted_score for c in components) / total_weight, 2)


def verdict_for(score: float) -> str:
    for threshold, label in VERDICT_BANDS:
        if score >= threshold:
            return label
    return "Poor Match"


def build_report(
    resume: ParsedResume,
    jd: ParsedJD,
    matches: list[SkillMatch],
    buckets: tuple[list[SkillMatch], list[SkillMatch], list[SkillMatch]],
    keyword_result: tuple[list[str], list[str], float],
    semantic_result,
) -> ATSReport:
    """Assemble the full report. Pure function of its inputs."""
    matched, partial, missing = buckets
    present_kw, missing_kw, coverage = keyword_result

    components = [
        score_skills(matches),
        score_semantic(semantic_result),
        score_keywords(present_kw, missing_kw, coverage),
        score_experience(resume, jd),
        score_education(resume, jd),
    ]
    by_name = {c.name: c for c in components}
    overall = compute_overall(components)

    # Relevance gate, applied last and disclosed.
    relevance = max(by_name["Skills Match"].raw_score,
                    by_name["Semantic Similarity"].raw_score)
    gate_applied = False
    if relevance < RELEVANCE_FLOOR and overall > RELEVANCE_CAP:
        gate_applied = True
        components.append(ScoreComponent(
            name="Domain Relevance Gate",
            raw_score=round(relevance, 2),
            weight=0.0,
            weighted_score=0.0,
            explanation=(
                f"Skills matched at {by_name['Skills Match'].raw_score:.0f}/100 and "
                f"semantic similarity at "
                f"{by_name['Semantic Similarity'].raw_score:.0f}/100, both below the "
                f"{RELEVANCE_FLOOR:.0f} relevance floor. Meeting the experience and "
                f"education bars cannot compensate for that, so the overall score "
                f"was capped from {overall:.2f} to {RELEVANCE_CAP:.0f}. This resume "
                f"and this job description are probably not in the same field."
            ),
            details={"uncapped_score": overall, "relevance": round(relevance, 2),
                     "floor": RELEVANCE_FLOOR, "cap": RELEVANCE_CAP},
        ))
        overall = RELEVANCE_CAP

    return ATSReport(
        overall_score=overall,
        verdict=verdict_for(overall),
        skills_match_score=by_name["Skills Match"].raw_score,
        experience_match_score=by_name["Experience Match"].raw_score,
        education_match_score=by_name["Education Match"].raw_score,
        keyword_match_score=by_name["Keyword Match"].raw_score,
        semantic_similarity_score=by_name["Semantic Similarity"].raw_score,
        matched_skills=matched,
        partially_matched_skills=partial,
        missing_skills=missing,
        missing_keywords=missing_kw,
        score_breakdown=components,
        engine_meta={
            "weights": dict(WEIGHTS),
            "relevance_gate_applied": gate_applied,
            "preferred_weight": PREFERRED_WEIGHT,
            "keyword_full_credit": KEYWORD_FULL_CREDIT,
            "semantic_backend": semantic_result.backend,
            "deterministic": True,
        },
    )


def _describe_candidate_experience(months: int) -> str:
    """Phrase the candidate's tenure as a complete sentence."""
    if months <= 0:
        return "No dated work experience was detected in the resume."
    return f"Candidate has {_fmt_months(months)} of listed experience."


def _fmt_months(months: int) -> str:
    if months <= 0:
        return "no formal experience"
    if months < 12:
        return f"{months} month{'s' if months != 1 else ''}"
    years = months / 12
    return f"{years:.1f} year{'s' if years != 1.0 else ''}"
