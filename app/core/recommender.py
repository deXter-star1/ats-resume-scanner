"""
Recommendation engine and overall candidate assessment.

Division of labour, and it is the whole point of this module:

  - The RULES decide WHAT to recommend. They read the report's numbers and emit
    prioritized, specific, actionable items. Fully deterministic.
  - The LLM, if configured, only REWRITES those items into better prose. It is
    never asked to invent a recommendation, never shown a scoring function, and
    never allowed to change a number.

If the model is unavailable, unconfigured, or errors, the rule output ships
as-is. The system degrades in fluency, never in correctness.
"""
from __future__ import annotations

import json
import os

from .categories import category_gap
from .models import (
    ATSReport,
    MatchType,
    ParsedJD,
    ParsedResume,
    QualityReport,
    Recommendation,
    SkillImportance,
)

PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}


# ==========================================================================
# Rule-based recommendations
# ==========================================================================

def build_recommendations(
    resume: ParsedResume,
    jd: ParsedJD,
    report: ATSReport,
    quality: QualityReport,
) -> list[Recommendation]:
    recs: list[Recommendation] = []

    recs += _skill_recommendations(report)
    recs += _keyword_recommendations(report, jd)
    recs += _experience_recommendations(resume, jd, report)
    recs += _education_recommendations(resume, jd, report)
    recs += _quality_recommendations(quality)
    recs += _category_recommendations(resume, report)

    recs.sort(key=lambda r: (PRIORITY_ORDER.get(r.priority, 3), r.category))
    return recs[:18]


def _skill_recommendations(report: ATSReport) -> list[Recommendation]:
    recs: list[Recommendation] = []

    missing_required = [m for m in report.missing_skills
                        if m.importance is SkillImportance.REQUIRED]
    missing_preferred = [m for m in report.missing_skills
                         if m.importance is SkillImportance.PREFERRED]

    if missing_required:
        names = ", ".join(m.display for m in missing_required[:5])
        recs.append(Recommendation(
            category="skills",
            priority="high",
            issue=f"{len(missing_required)} required skill(s) have no evidence: {names}.",
            action=(
                "For any of these you have actually used, add them explicitly to your "
                "skills line and name them inside a project or role bullet. Listing a "
                "skill without a usage example is weak; a bullet showing the skill "
                "solving a problem is strong. Do not list ones you have not used."
            ),
            example=(f"Instead of adding '{missing_required[0].display}' to a skills "
                     f"list alone, write a bullet: 'Deployed the service with "
                     f"{missing_required[0].display}, cutting release time from "
                     f"2 hours to 15 minutes.'")
        ))

    # Partial matches are the cheapest wins: the capability is already there,
    # only the wording is missing.
    partial_required = [m for m in report.partially_matched_skills
                        if m.importance is SkillImportance.REQUIRED]
    if partial_required:
        top = partial_required[0]
        shown = partial_required[:4]
        names = ", ".join(m.display for m in shown)
        if len(partial_required) > len(shown):
            names += f" and {len(partial_required) - len(shown)} more"
        recs.append(Recommendation(
            category="skills",
            priority="high",
            issue=(f"{len(partial_required)} required skill(s) matched only "
                   f"indirectly: {names}."),
            action=(
                "These are your fastest gains. The parser found related technology "
                "but not the term the job description uses, so a keyword filter may "
                "score you as missing it entirely. If you have used the exact "
                "technology, name it exactly as the posting does."
            ),
            example=(f"{top.note} If you have hands-on {top.display}, name it "
                     f"directly rather than relying on the related term.")
        ))

    if missing_preferred and not missing_required:
        names = ", ".join(m.display for m in missing_preferred[:4])
        recs.append(Recommendation(
            category="skills",
            priority="low",
            issue=f"Preferred skills not evidenced: {names}.",
            action=("You meet the required list. These are differentiators, not "
                    "blockers. A small project using one of them would separate you "
                    "from candidates who only meet the minimum."),
            example=None,
        ))

    return recs


def _keyword_recommendations(report: ATSReport, jd: ParsedJD) -> list[Recommendation]:
    if not report.missing_keywords:
        return []

    # Prefer multi-word phrases: they carry domain meaning, whereas single
    # words are often incidental.
    phrases = [k for k in report.missing_keywords if " " in k][:6]
    singles = [k for k in report.missing_keywords if " " not in k][:6]
    shortlist = (phrases + singles)[:8]

    priority = "high" if report.keyword_match_score < 40 else "medium"

    return [Recommendation(
        category="keywords",
        priority=priority,
        issue=(f"{len(report.missing_keywords)} job-description terms do not appear "
               f"in the resume. Keyword match scored "
               f"{report.keyword_match_score:.0f}/100."),
        action=(
            "Work the relevant ones into existing bullets using the posting's own "
            "vocabulary. This is rewording work you have already done, not adding "
            "claims. Skip any term that does not describe something you did."
        ),
        example=f"Terms worth working in: {', '.join(shortlist)}.",
    )]


def _experience_recommendations(
    resume: ParsedResume, jd: ParsedJD, report: ATSReport
) -> list[Recommendation]:
    recs: list[Recommendation] = []

    if report.experience_match_score < 70 and jd.min_experience_months > 0:
        shortfall = jd.min_experience_months - resume.total_experience_months
        recs.append(Recommendation(
            category="experience",
            priority="medium",
            issue=(f"Listed experience is roughly {max(0, shortfall)} months short of "
                   f"the stated minimum."),
            action=(
                "You cannot manufacture years, but you can make the ones you have "
                "legible. Add explicit date ranges to every role and project, "
                "include internships and freelance work as dated entries, and give "
                "substantial projects a duration. Parsers only count what they can "
                "read as a date range."
            ),
            example="Format dates consistently as 'Jan 2025 - Aug 2025'.",
        ))

    undated = [e for e in resume.experience if not e.start]
    if undated:
        recs.append(Recommendation(
            category="experience",
            priority="high",
            issue=f"{len(undated)} role(s) have no machine-readable date range.",
            action=("Add a 'Mon YYYY - Mon YYYY' range to each. Without it an ATS "
                    "computes your total experience as zero for that role."),
            example=None,
        ))

    if not resume.experience and resume.projects:
        recs.append(Recommendation(
            category="experience",
            priority="medium",
            issue="No dated work experience section was found.",
            action=(
                "With projects but no roles, give the projects the structure of "
                "experience entries: a date range, your role, and outcome-focused "
                "bullets. Deployed projects with real users are legitimate "
                "experience and should be presented that way."
            ),
            example="'Costume Shop Manager | Solo Developer | Mar 2025 - Present'",
        ))

    return recs


def _education_recommendations(
    resume: ParsedResume, jd: ParsedJD, report: ATSReport
) -> list[Recommendation]:
    if report.education_match_score >= 100:
        return []

    if not resume.education:
        return [Recommendation(
            category="education",
            priority="high",
            issue="No education entry could be parsed from the resume.",
            action=(
                "Add a clearly headed 'Education' section with the degree spelled "
                "out, the institution, and years. If your degree is there but was "
                "not detected, the formatting is likely the problem."
            ),
            example="'Bachelor of Engineering in Electronics and Telecommunication'",
        )]

    return [Recommendation(
        category="education",
        priority="low",
        issue=(f"Education level is below the posting's stated requirement "
               f"(scored {report.education_match_score:.0f}/100)."),
        action=(
            "Degree requirements are frequently softer than they read, especially "
            "at startups. Strengthen the surrounding evidence: relevant coursework, "
            "certifications, and shipped projects. Do not misrepresent the degree."
        ),
        example=None,
    )]


def _quality_recommendations(quality: QualityReport) -> list[Recommendation]:
    recs: list[Recommendation] = []

    if quality.quantified_bullet_ratio < 0.3:
        recs.append(Recommendation(
            category="quality",
            priority="high",
            issue=(f"Only {quality.quantified_bullet_ratio:.0%} of bullets contain "
                   f"a number."),
            action=(
                "Quantify outcomes. This is the highest-leverage edit available and "
                "costs nothing but recall. Scale, latency, accuracy, time saved, "
                "users served, volume processed all work."
            ),
            example=("'Built a triage system' becomes 'Built a triage system "
                     "evaluated on 50 real tickets at 74% routing accuracy'."),
        ))

    if quality.structure_score < 75:
        missing = ", ".join(quality.sections_missing) or "several"
        recs.append(Recommendation(
            category="structure",
            priority="high",
            issue=f"Resume structure scored {quality.structure_score:.0f}/100. "
                  f"Missing sections: {missing}.",
            action=(
                "Use conventional headings exactly: Summary, Skills, Experience, "
                "Projects, Education, Certifications. Parsers route content by "
                "heading, and creative section names get content dropped."
            ),
            example=None,
        ))

    if quality.grammar_score < 80:
        top = [i for i in quality.issues
               if "person" in i or "Contains" in i or "passive" in i][:3]
        recs.append(Recommendation(
            category="quality",
            priority="medium",
            issue=f"Language quality scored {quality.grammar_score:.0f}/100.",
            action=(
                "Cut first-person pronouns, replace responsibility language with "
                "achievement language, and open each bullet with a strong verb."
            ),
            example=" ".join(top) if top else None,
        ))

    if quality.action_verb_ratio < 0.5:
        recs.append(Recommendation(
            category="quality",
            priority="medium",
            issue=(f"Only {quality.action_verb_ratio:.0%} of bullets open with an "
                   f"action verb."),
            action=("Start every bullet with a verb: Built, Designed, Deployed, "
                    "Reduced, Automated, Shipped."),
            example=None,
        ))

    if quality.formatting_score < 70:
        recs.append(Recommendation(
            category="quality",
            priority="medium",
            issue=f"Formatting scored {quality.formatting_score:.0f}/100.",
            action=("Aim for 350-850 words on one page, consistent bullet markers, "
                    "no tables or text boxes, and contact details in the header."),
            example=None,
        ))

    return recs


def _category_recommendations(
    resume: ParsedResume, report: ATSReport
) -> list[Recommendation]:
    if not report.job_categories:
        return []

    best = report.job_categories[0]
    gaps = category_gap(resume, best.category)
    if not gaps:
        return []

    return [Recommendation(
        category="skills",
        priority="low",
        issue=f"Your profile reads closest to {best.category}.",
        action=(
            f"To strengthen that positioning, the most common gaps against a typical "
            f"{best.category} profile are below. Treat this as a learning roadmap, "
            f"not resume filler."
        ),
        example=f"Highest-value gaps: {', '.join(gaps)}.",
    )]


# ==========================================================================
# Overall assessment
# ==========================================================================

def build_assessment(
    resume: ParsedResume, jd: ParsedJD, report: ATSReport, quality: QualityReport
) -> str:
    """Deterministic narrative summary built purely from computed values."""
    name = resume.contact.name or "The candidate"
    role = jd.title or "this role"

    strongest = max(report.score_breakdown, key=lambda c: c.raw_score)
    weakest = min(report.score_breakdown, key=lambda c: c.raw_score)

    req_matched = sum(1 for m in report.matched_skills
                      if m.importance is SkillImportance.REQUIRED)
    req_total = sum(1 for m in (report.matched_skills + report.partially_matched_skills
                                + report.missing_skills)
                    if m.importance is SkillImportance.REQUIRED)

    parts = [
        f"{name} scores {report.overall_score:.0f}/100 against {role}, "
        f"a {report.verdict.lower()}.",
        f"Of {req_total} required skills, {req_matched} are matched directly and "
        f"{sum(1 for m in report.partially_matched_skills if m.importance is SkillImportance.REQUIRED)} "
        f"partially through related technology.",
        f"The strongest dimension is {strongest.name.lower()} at "
        f"{strongest.raw_score:.0f}/100; the weakest is {weakest.name.lower()} at "
        f"{weakest.raw_score:.0f}/100.",
    ]

    if report.job_categories:
        parts.append(
            f"The overall skill profile reads closest to "
            f"{report.job_categories[0].category}."
        )

    parts.append(
        f"Resume quality is {quality.overall:.0f}/100 "
        f"({len(quality.issues)} issue(s) flagged, "
        f"{len(quality.strengths)} strength(s) noted)."
    )

    if report.overall_score >= 65:
        parts.append("This is a submittable application; the recommendations below "
                     "are refinements rather than blockers.")
    elif report.overall_score >= 50:
        parts.append("Address the high-priority items before submitting; the gap "
                     "is closable with editing rather than new experience.")
    else:
        parts.append("The gap here is substantial. Check whether the mismatch is "
                     "presentational or genuine before investing time in this "
                     "application.")

    return " ".join(parts)


# ==========================================================================
# Optional LLM enrichment
# ==========================================================================

ENRICH_SYSTEM_PROMPT = """You rewrite resume feedback so it is clearer and more direct.

STRICT RULES:
- Do not invent new recommendations. Rewrite only what you are given.
- Do not mention, alter, or infer any score, percentage, or number that is not
  already present in the input.
- Keep each item's category and priority exactly as provided.
- Be concrete and specific. Cut hedging and filler.
- Return ONLY a JSON array. No prose, no markdown fences.

Each element must be: {"issue": str, "action": str, "example": str or null}
Return the elements in the same order you received them."""


def enrich_recommendations(
    recs: list[Recommendation], api_key: str | None = None
) -> list[Recommendation]:
    """
    Optional pass: improve wording via an LLM. Returns the input unchanged on
    any failure, and validates that the model returned the same number of
    items before accepting anything.
    """
    api_key = api_key or os.getenv("GEMINI_API_KEY")
    if not api_key or not recs:
        return recs

    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-1.5-flash")

        payload = json.dumps([
            {"category": r.category, "priority": r.priority, "issue": r.issue,
             "action": r.action, "example": r.example}
            for r in recs
        ], indent=2)

        response = model.generate_content(
            f"{ENRICH_SYSTEM_PROMPT}\n\nItems:\n{payload}",
            generation_config={"temperature": 0.3, "max_output_tokens": 2048},
        )

        text = response.text.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            text = text[4:] if text.lower().startswith("json") else text

        data = json.loads(text)
        if not isinstance(data, list) or len(data) != len(recs):
            return recs

        enriched: list[Recommendation] = []
        for original, updated in zip(recs, data):
            enriched.append(Recommendation(
                category=original.category,       # never taken from the model
                priority=original.priority,       # never taken from the model
                issue=str(updated.get("issue") or original.issue),
                action=str(updated.get("action") or original.action),
                example=updated.get("example") or original.example,
            ))
        return enriched

    except Exception:                                          # noqa: BLE001
        return recs
