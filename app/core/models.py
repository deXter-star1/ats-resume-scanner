"""
Domain models for the ATS Resume Scanner.

Deliberately plain dataclasses (not Pydantic) so the scoring engine can be
imported and unit-tested without FastAPI/Pydantic installed. Pydantic schemas
live in app/api/schemas.py and wrap these at the HTTP boundary only.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


# --------------------------------------------------------------------------
# Enums
# --------------------------------------------------------------------------

class MatchType(str, Enum):
    """How a required skill was satisfied by the resume."""
    EXACT = "exact"              # canonical name or alias present
    CHILD = "child"              # JD wants Python, resume shows Django
    PARENT = "parent"            # JD wants Django, resume shows Python
    SIBLING = "sibling"          # JD wants PostgreSQL, resume shows MySQL
    FUZZY = "fuzzy"              # string-level near match (typo tolerance)
    MISSING = "missing"


class SkillImportance(str, Enum):
    REQUIRED = "required"
    PREFERRED = "preferred"


class EducationLevel(int, Enum):
    """Ordinal so comparisons are trivial: candidate >= required."""
    NONE = 0
    HIGH_SCHOOL = 1
    DIPLOMA = 2
    BACHELORS = 3
    MASTERS = 4
    DOCTORATE = 5


# --------------------------------------------------------------------------
# Resume-side structures
# --------------------------------------------------------------------------

@dataclass
class ContactInfo:
    name: str | None = None
    email: str | None = None
    phone: str | None = None
    linkedin: str | None = None
    github: str | None = None
    portfolio: str | None = None
    location: str | None = None


@dataclass
class EducationEntry:
    degree_raw: str = ""
    level: EducationLevel = EducationLevel.NONE
    field_of_study: str | None = None
    institution: str | None = None
    start_year: int | None = None
    end_year: int | None = None
    score_raw: str | None = None          # "8.2 CGPA" / "78%"


@dataclass
class ExperienceEntry:
    title: str | None = None
    organization: str | None = None
    start: str | None = None              # normalized "YYYY-MM"
    end: str | None = None                # "YYYY-MM" or "present"
    months: int = 0
    is_internship: bool = False
    bullets: list[str] = field(default_factory=list)


@dataclass
class ProjectEntry:
    name: str | None = None
    description: str = ""
    tech: list[str] = field(default_factory=list)
    url: str | None = None


@dataclass
class ParsedResume:
    """Everything extracted from a resume file."""
    raw_text: str = ""
    source_format: str = "txt"            # pdf | docx | txt
    contact: ContactInfo = field(default_factory=ContactInfo)
    sections: dict[str, str] = field(default_factory=dict)   # section -> raw text
    skills: list[str] = field(default_factory=list)          # canonical skill ids
    skills_raw: list[str] = field(default_factory=list)      # surface forms found
    education: list[EducationEntry] = field(default_factory=list)
    experience: list[ExperienceEntry] = field(default_factory=list)
    projects: list[ProjectEntry] = field(default_factory=list)
    certifications: list[str] = field(default_factory=list)
    achievements: list[str] = field(default_factory=list)
    total_experience_months: int = 0
    highest_education: EducationLevel = EducationLevel.NONE
    word_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return _enum_safe(asdict(self))


# --------------------------------------------------------------------------
# Job-description-side structures
# --------------------------------------------------------------------------

@dataclass
class JDSkill:
    skill_id: str                         # canonical id from taxonomy
    surface: str                          # as written in the JD
    importance: SkillImportance = SkillImportance.REQUIRED


@dataclass
class ParsedJD:
    raw_text: str = ""
    title: str | None = None
    sections: dict[str, str] = field(default_factory=dict)
    required_skills: list[JDSkill] = field(default_factory=list)
    preferred_skills: list[JDSkill] = field(default_factory=list)
    min_experience_months: int = 0
    max_experience_months: int | None = None
    min_education: EducationLevel = EducationLevel.NONE
    keywords: list[str] = field(default_factory=list)   # non-skill ATS keywords
    word_count: int = 0

    @property
    def all_skills(self) -> list[JDSkill]:
        return self.required_skills + self.preferred_skills

    def to_dict(self) -> dict[str, Any]:
        return _enum_safe(asdict(self))


# --------------------------------------------------------------------------
# Matching / scoring structures
# --------------------------------------------------------------------------

@dataclass
class SkillMatch:
    """One JD skill, resolved against the resume."""
    skill_id: str
    display: str
    importance: SkillImportance
    match_type: MatchType
    credit: float = 0.0                   # 0.0 - 1.0 partial credit awarded
    evidence: str | None = None           # what in the resume satisfied it
    note: str | None = None               # human-readable explanation


@dataclass
class ScoreComponent:
    """One weighted line in the explainable score breakdown."""
    name: str
    raw_score: float                      # 0-100 before weighting
    weight: float                         # 0-1, weights sum to 1.0
    weighted_score: float                 # raw * weight
    explanation: str = ""
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class QualityReport:
    readability_score: float = 0.0        # 0-100 normalized
    readability_grade: float = 0.0        # Flesch-Kincaid grade level
    structure_score: float = 0.0
    grammar_score: float = 0.0
    formatting_score: float = 0.0
    word_count: int = 0
    issues: list[str] = field(default_factory=list)
    strengths: list[str] = field(default_factory=list)
    sections_present: list[str] = field(default_factory=list)
    sections_missing: list[str] = field(default_factory=list)
    action_verb_ratio: float = 0.0
    quantified_bullet_ratio: float = 0.0

    @property
    def overall(self) -> float:
        return round(
            0.30 * self.structure_score
            + 0.25 * self.grammar_score
            + 0.25 * self.readability_score
            + 0.20 * self.formatting_score,
            2,
        )


@dataclass
class Recommendation:
    category: str                         # skills | experience | keywords | quality | structure
    priority: str                         # high | medium | low
    issue: str
    action: str
    example: str | None = None


@dataclass
class JobCategoryScore:
    category: str
    confidence: float                     # 0-1
    matched_signals: list[str] = field(default_factory=list)


@dataclass
class ATSReport:
    """The full deliverable."""
    overall_score: float = 0.0
    verdict: str = ""                     # Strong Match / Good / Moderate / Weak
    skills_match_score: float = 0.0
    experience_match_score: float = 0.0
    education_match_score: float = 0.0
    keyword_match_score: float = 0.0
    semantic_similarity_score: float = 0.0

    matched_skills: list[SkillMatch] = field(default_factory=list)
    partially_matched_skills: list[SkillMatch] = field(default_factory=list)
    missing_skills: list[SkillMatch] = field(default_factory=list)
    missing_keywords: list[str] = field(default_factory=list)

    score_breakdown: list[ScoreComponent] = field(default_factory=list)
    quality: QualityReport = field(default_factory=QualityReport)
    recommendations: list[Recommendation] = field(default_factory=list)
    job_categories: list[JobCategoryScore] = field(default_factory=list)
    overall_assessment: str = ""

    analysis_id: str | None = None
    created_at: str | None = None
    engine_meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = _enum_safe(asdict(self))
        # asdict() walks declared dataclass fields only, so computed @property
        # values are dropped silently. QualityReport.overall is a property, and
        # without this line every JSON consumer -- the web UI included -- sees
        # the key as simply missing.
        if isinstance(data.get("quality"), dict):
            data["quality"]["overall"] = self.quality.overall
        return data


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _enum_safe(obj: Any) -> Any:
    """asdict() leaves Enum instances in place; JSON needs their values."""
    if isinstance(obj, dict):
        return {k: _enum_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_enum_safe(v) for v in obj]
    if isinstance(obj, Enum):
        return obj.value
    return obj
