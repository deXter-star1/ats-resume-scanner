"""
Job description parsing: raw JD text -> ParsedJD.

The load-bearing decision here is the required-vs-preferred split, because it
drives the skills weighting downstream. Two signals are used, in priority order:

  1. Section membership. If a skill sits under a "Nice to have" heading, it is
     preferred. This is the strongest signal and overrides everything else.
  2. Sentence-level cues. "Familiarity with Kafka is a plus" is preferred even
     inside a REQUIREMENTS block.

Falling back to "everything is required" would inflate the missing-skills list
and push scores artificially low for candidates who are actually a good fit.
"""
from __future__ import annotations

import re
from collections import Counter

from .models import EducationLevel, JDSkill, ParsedJD, SkillImportance
from .resume_parser import DEGREE_PATTERNS
from .taxonomy import get_taxonomy

# --------------------------------------------------------------------------
# Section headers
# --------------------------------------------------------------------------

JD_SECTION_PATTERNS: dict[str, list[str]] = {
    "required": [
        "requirements", "required skills", "must have", "must haves", "qualifications",
        "required qualifications", "minimum qualifications", "what we're looking for",
        "what we are looking for", "who you are", "skills required", "eligibility",
        "required experience", "basic qualifications", "essential skills",
        "technical requirements", "key requirements", "candidate requirements",
    ],
    "preferred": [
        "preferred", "nice to have", "nice to haves", "good to have", "bonus points",
        "bonus", "preferred qualifications", "preferred skills", "desirable",
        "plus points", "added advantage", "optional", "you might also have",
        "extra credit", "would be a plus", "additional skills",
    ],
    "responsibilities": [
        "responsibilities", "what you'll do", "what you will do", "the role",
        "your role", "job description", "duties", "key responsibilities",
        "day to day", "role overview", "about the role", "you will",
    ],
    "about": [
        "about us", "about the company", "who we are", "company overview",
        "our mission", "why join us", "benefits", "perks", "compensation",
        "what we offer", "equal opportunity", "how to apply",
    ],
}

_JD_HEADER_INDEX: dict[str, str] = {
    h.lower(): key for key, headers in JD_SECTION_PATTERNS.items() for h in headers
}

# Sentence-level cues that mark a skill as optional even outside a preferred block.
PREFERRED_CUES = re.compile(
    r"\b(nice to have|good to have|preferred|preferable|plus|bonus|advantage|"
    r"desirable|ideally|optional|would be great|a plus|familiarity with|"
    r"exposure to|awareness of|willingness to learn|开)\b",
    re.I,
)

# Cues that force required status even inside an ambiguous block.
REQUIRED_CUES = re.compile(
    r"\b(must have|must possess|required|mandatory|essential|strong (?:knowledge|command|grasp)|"
    r"proficien\w*|solid (?:understanding|experience)|hands[\s-]on experience|"
    r"demonstrated experience|expert\w*)\b",
    re.I,
)

# Sections whose skills are structurally optional.
_PREFERRED_SECTIONS = {"preferred"}
# Sections we do NOT mine for skills at all (boilerplate, benefits, EEO text).
_IGNORED_SECTIONS = {"about"}

TITLE_HINTS = re.compile(
    r"\b(engineer|developer|scientist|analyst|manager|architect|intern|designer|"
    r"consultant|specialist|lead|associate|researcher|administrator|admin|"
    r"programmer|sre|devops|full[\s-]?stack|frontend|front[\s-]end|backend|back[\s-]end)\b",
    re.I,
)

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "for", "of", "to",
    "in", "on", "at", "by", "with", "from", "as", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "shall", "should", "may", "might", "can", "could", "must", "we", "you", "your",
    "our", "us", "they", "them", "their", "this", "that", "these", "those", "it",
    "its", "he", "she", "his", "her", "who", "whom", "which", "what", "when",
    "where", "why", "how", "all", "any", "both", "each", "few", "more", "most",
    "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so",
    "than", "too", "very", "just", "also", "about", "into", "over", "under",
    "years", "year", "months", "month", "work", "working", "team", "teams",
    "role", "job", "position", "candidate", "candidates", "company", "looking",
    "join", "help", "using", "use", "used", "strong", "good", "great", "excellent",
    "ability", "able", "experience", "experienced", "knowledge", "skills", "skill",
    "plus", "etc", "including", "include", "includes", "well", "new", "across",
    "within", "per", "via", "like", "want", "need", "needs", "make", "get",
}

# Hiring boilerplate. These appear in nearly every JD, so matching them proves
# nothing about fit -- surfacing them as "missing keywords" would send the
# candidate off to stuff worthless terms into their resume.
BOILERPLATE = {
    "bachelor", "bachelors", "master", "masters", "phd", "degree", "diploma",
    "graduate", "graduation", "university", "college", "computer science",
    "computer", "science", "equivalent", "fresher", "freshers", "welcome",
    "qualification", "qualifications", "requirement", "requirements",
    "responsibility", "responsibilities", "preferred", "required", "mandatory",
    "familiarity", "exposure", "understanding", "proficiency", "proficient",
    "hands-on", "handson", "solid", "demonstrated", "opportunity", "employer",
    "salary", "benefits", "compensation", "apply", "application", "resume",
    "candidate", "applicant", "full-time", "part-time", "remote", "onsite",
    "hybrid", "location", "office", "years experience", "nice", "bonus",
    "advantage", "plus points", "must", "should", "expected", "ideal",
    # Degree abbreviations. These get scraped out of eligibility lines
    # ("B.E/B.Tech/BCA/B.Sc/M.Sc") and are worthless as keyword advice --
    # telling a candidate to work "b.sc m.sc" into their resume is nonsense.
    "b.e", "be", "b.tech", "btech", "bca", "b.sc", "bsc", "bs",
    "m.e", "m.tech", "mtech", "mca", "m.sc", "msc", "ms", "mba", "bba",
    "b.com", "bcom", "m.com", "diploma", "pg", "ug",
    # Generic hiring/industry filler with no differentiating signal
    "intern", "internship", "interns", "trainee", "student", "students",
    "software", "technology", "technologies", "developer", "developers",
    "engineer", "engineers", "development", "basic", "basics", "assist",
    "concepts", "concept", "freshers", "immediate", "joiner", "notice",
    "period", "stipend", "duration", "shift", "timings", "interested",
    "mentioned", "ranges", "range",
}


def _is_boilerplate(term: str) -> bool:
    if term in BOILERPLATE:
        return True
    # A bigram is junk if EITHER half is boilerplate -- 'science engineering'
    # and 'degree required' carry no more signal than their parts.
    return any(p in BOILERPLATE for p in term.split())


# ==========================================================================
# Entry point
# ==========================================================================

def parse_jd(text: str) -> ParsedJD:
    from .ingestion import normalize_text

    text = normalize_text(text)
    sections = segment_jd_sections(text)

    jd = ParsedJD(
        raw_text=text,
        title=extract_title(text),
        sections=sections,
        word_count=len(text.split()),
    )

    required, preferred = extract_jd_skills(sections, text)
    jd.required_skills = required
    jd.preferred_skills = preferred

    jd.min_experience_months, jd.max_experience_months = extract_experience_requirement(text)
    jd.min_education = extract_education_requirement(text)
    jd.keywords = extract_keywords(sections, text)

    return jd


# ==========================================================================
# Sections
# ==========================================================================

def segment_jd_sections(text: str) -> dict[str, str]:
    """
    JDs are far less structured than resumes. Headers may be inline
    ('Nice to have:') rather than on their own line, so a header match is
    accepted when the line *starts* with a known phrase followed by a colon.
    """
    lines = text.split("\n")
    marks: list[tuple[int, str, str]] = []   # (line_no, section_key, inline_remainder)

    for i, line in enumerate(lines):
        key, remainder = _match_jd_header(line)
        if key:
            marks.append((i, key, remainder))

    if not marks:
        return {"_full": text}

    sections: dict[str, str] = {}
    if marks[0][0] > 0:
        sections["_intro"] = "\n".join(lines[: marks[0][0]]).strip()

    for idx, (line_no, key, remainder) in enumerate(marks):
        end = marks[idx + 1][0] if idx + 1 < len(marks) else len(lines)
        body = "\n".join(lines[line_no + 1 : end]).strip()
        if remainder:
            body = (remainder + "\n" + body).strip()
        if body:
            sections[key] = (sections.get(key, "") + "\n" + body).strip()

    return sections


def _match_jd_header(line: str) -> tuple[str | None, str]:
    """Return (section_key, inline_remainder_after_colon)."""
    stripped = line.strip()
    if not stripped or len(stripped) > 120:
        return None, ""

    # Inline form: "Nice to have: Kafka, Spark"
    if ":" in stripped:
        head, _, tail = stripped.partition(":")
        norm = _norm_header(head)
        if norm in _JD_HEADER_INDEX:
            return _JD_HEADER_INDEX[norm], tail.strip()

    if len(stripped) > 60:
        return None, ""

    norm = _norm_header(stripped)
    if norm in _JD_HEADER_INDEX:
        return _JD_HEADER_INDEX[norm], ""

    # Tolerate trailing decoration: "REQUIREMENTS ---"
    norm2 = re.sub(r"[\-_=~\*]+$", "", norm).strip()
    if norm2 in _JD_HEADER_INDEX:
        return _JD_HEADER_INDEX[norm2], ""

    return None, ""


def _norm_header(text: str) -> str:
    cleaned = re.sub(r"^[\-\*\u2022\d\.\)\s]+", "", text)
    cleaned = re.sub(r"[:\-_=~\s]+$", "", cleaned)
    cleaned = re.sub(r"[^a-z0-9'\s]", " ", cleaned.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def extract_title(text: str) -> str | None:
    """Job title is nearly always in the first few non-empty lines."""
    for line in [ln.strip() for ln in text.split("\n")[:6] if ln.strip()]:
        if len(line) > 90 or _match_jd_header(line)[0]:
            continue
        if TITLE_HINTS.search(line):
            cleaned = re.split(r"\s*[\|\u2022\u2013\u2014]\s*|\s+at\s+|\s*[-]\s+", line)[0]
            cleaned = re.sub(r"^(job title|role|position)\s*[:\-]\s*", "", cleaned, flags=re.I)
            return cleaned.strip(" :-,")[:120] or None
    return None


# ==========================================================================
# Skills: required vs preferred
# ==========================================================================

def extract_jd_skills(
    sections: dict[str, str], full_text: str
) -> tuple[list[JDSkill], list[JDSkill]]:
    tax = get_taxonomy()
    verdicts: dict[str, tuple[SkillImportance, str]] = {}

    def _consider(blob: str, section_key: str) -> None:
        for line in _sentences(blob):
            found = tax.extract_skills(line)
            if not found:
                continue
            importance = _classify_line(line, section_key)
            for sid, surface in found.items():
                prev = verdicts.get(sid)
                # REQUIRED wins ties: a skill named as required anywhere in the
                # JD stays required even if it also appears in a soft sentence.
                if prev is None or (
                    prev[0] is SkillImportance.PREFERRED
                    and importance is SkillImportance.REQUIRED
                ):
                    verdicts[sid] = (importance, surface)

    scanned_any = False
    for key, blob in sections.items():
        if key in _IGNORED_SECTIONS:
            continue
        scanned_any = True
        _consider(blob, key)

    if not scanned_any or not verdicts:
        _consider(full_text, "_full")

    required = [
        JDSkill(skill_id=sid, surface=surface, importance=imp)
        for sid, (imp, surface) in sorted(verdicts.items())
        if imp is SkillImportance.REQUIRED
    ]
    preferred = [
        JDSkill(skill_id=sid, surface=surface, importance=imp)
        for sid, (imp, surface) in sorted(verdicts.items())
        if imp is SkillImportance.PREFERRED
    ]
    return required, preferred


def _classify_line(line: str, section_key: str) -> SkillImportance:
    """Section membership first, then sentence cues."""
    if section_key in _PREFERRED_SECTIONS:
        # An explicit "must have" inside a preferred block is a rare authoring
        # slip, but honour it if present.
        return (SkillImportance.REQUIRED if REQUIRED_CUES.search(line)
                else SkillImportance.PREFERRED)

    if PREFERRED_CUES.search(line) and not REQUIRED_CUES.search(line):
        return SkillImportance.PREFERRED
    return SkillImportance.REQUIRED


def _sentences(text: str) -> list[str]:
    """Split into scoring units: bullets are units, sentences are units."""
    units: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if re.match(r"^[\-\*\u2022]", line):
            units.append(re.sub(r"^[\-\*\u2022]\s*", "", line))
        else:
            units.extend(p.strip() for p in re.split(r"(?<=[.;!?])\s+", line) if p.strip())
    return units


# ==========================================================================
# Experience requirement
# ==========================================================================

RANGE_RE = re.compile(
    r"(\d{1,2})\s*(?:\+)?\s*(?:-|to|\u2013)\s*(\d{1,2})\s*\+?\s*(?:years?|yrs?)", re.I)
MIN_RE = re.compile(
    r"(?:at least|minimum(?: of)?|min\.?|over|more than|)\s*(\d{1,2})\s*\+?\s*(?:years?|yrs?)", re.I)
MONTHS_RE = re.compile(r"(\d{1,2})\s*\+?\s*months?", re.I)
FRESHER_RE = re.compile(
    r"\b(fresher|freshers|entry[\s-]level|no prior experience|0[\s-]*(?:-|to)?\s*1\s*years?|"
    r"recent graduate|new grad|final[\s-]year student)\b", re.I)


def extract_experience_requirement(text: str) -> tuple[int, int | None]:
    """Returns (min_months, max_months|None)."""
    # A range beats a bare minimum: "3-5 years" is more specific than "5 years".
    if m := RANGE_RE.search(text):
        lo, hi = int(m.group(1)), int(m.group(2))
        if lo <= hi <= 50:
            return lo * 12, hi * 12

    if FRESHER_RE.search(text):
        return 0, 12

    candidates: list[int] = []
    for m in MIN_RE.finditer(text):
        window = text[max(0, m.start() - 60) : m.end() + 20].lower()
        # Ignore company-age noise: "a 10 year old company", "10 years in market"
        if re.search(r"\b(founded|established|since|old company|in business|market)\b", window):
            continue
        yrs = int(m.group(1))
        if 0 < yrs <= 50:
            candidates.append(yrs * 12)

    if candidates:
        return min(candidates), None

    if m := MONTHS_RE.search(text):
        months = int(m.group(1))
        if 0 < months <= 60:
            return months, None

    return 0, None


def extract_education_requirement(text: str) -> EducationLevel:
    """
    Lowest acceptable degree wins. 'Bachelor's or Master's' means a Bachelor's
    is sufficient, so we must not read the Master's as the floor.
    """
    low = text.lower()
    levels = [level for pattern, level in DEGREE_PATTERNS if re.search(pattern, low)]
    if not levels:
        return EducationLevel.NONE
    # Only an explicit waiver drops the requirement. "or equivalent" almost
    # always means an equivalent *degree*, not "no degree required" -- reading
    # it as a waiver would silently zero out the education score.
    if re.search(r"\b(degree not required|no degree required|degree optional|"
                 r"self[\s-]taught welcome|in lieu of a degree)\b", low):
        return EducationLevel.NONE
    return min(levels, key=lambda lv: lv.value)


# ==========================================================================
# ATS keywords (non-skill terms)
# ==========================================================================

SECTION_WEIGHTS = {
    "required": 3.0,
    "responsibilities": 2.0,
    "preferred": 1.0,
    "_intro": 1.0,
    "_full": 1.5,
    "about": 0.0,
}


def extract_keywords(sections: dict[str, str], full_text: str, top_n: int = 25) -> list[str]:
    """
    Surface non-skill terms an ATS keyword filter would key on: domain nouns
    ('healthcare', 'compliance'), methodology words ('scalable', 'production'),
    role nouns ('stakeholders'). Skills are excluded because they are already
    scored, in detail, by the skills component.

    Deterministic by construction: weighted frequency, ties broken alphabetically.
    """
    tax = get_taxonomy()
    skill_surfaces = {s.lower() for s in tax.extract_skills(full_text).values()}
    skill_tokens = {t for surface in skill_surfaces for t in surface.split()}

    scores: Counter[str] = Counter()
    blobs = sections if sections else {"_full": full_text}

    for key, blob in blobs.items():
        weight = SECTION_WEIGHTS.get(key, 1.0)
        if weight == 0.0:
            continue
        for term in _candidate_terms(blob):
            parts = term.split()
            # Reject if the term IS a skill, or if any half of a bigram is a
            # skill token -- 'sql hands-on' and 'tensorflow solid' are artifacts
            # of the n-gram window crossing a skill boundary, not real keywords.
            if term in skill_surfaces or any(p in skill_tokens for p in parts):
                continue
            if _is_boilerplate(term):
                continue
            # Bigrams carry more meaning than unigrams ('vector store' beats
            # 'store'), so they get a modest boost in the ranking.
            boost = 1.3 if len(parts) > 1 else 1.0
            scores[term] += weight * boost

    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [term for term, score in ranked if score >= 1.0][:top_n]


def _candidate_terms(text: str) -> list[str]:
    """Unigrams and bigrams, stopword-filtered, lowercased."""
    words = re.findall(r"[A-Za-z][A-Za-z0-9\+\#\.\-]{1,}", text.lower())
    words = [w.strip(".-") for w in words]

    terms: list[str] = []
    for w in words:
        if len(w) > 2 and w not in STOPWORDS and not w.isdigit():
            terms.append(w)

    for a, b in zip(words, words[1:]):
        if a in STOPWORDS or b in STOPWORDS:
            continue
        if len(a) > 2 and len(b) > 2:
            terms.append(f"{a} {b}")

    return terms
