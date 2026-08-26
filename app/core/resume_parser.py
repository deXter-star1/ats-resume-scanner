"""
Resume parsing: normalized text -> ParsedResume.

Design note on "NLP": skill extraction here is taxonomy-driven, not NER-driven.
Off-the-shelf NER models tag ORG/PRODUCT and are unreliable on skill spans
(they routinely miss 'scikit-learn' and tag 'React' as an ORG). The genuine NLP
lives in the semantic embedding layer (embeddings.py). spaCy is used opportun-
istically for person-name detection only, with a regex fallback so the system
never hard-depends on a model download.
"""
from __future__ import annotations

import re
from datetime import date

from .models import (
    ContactInfo,
    EducationEntry,
    EducationLevel,
    ExperienceEntry,
    ParsedResume,
    ProjectEntry,
)
from .taxonomy import get_taxonomy

# --------------------------------------------------------------------------
# Section headers
# --------------------------------------------------------------------------

SECTION_PATTERNS: dict[str, list[str]] = {
    "summary": ["summary", "professional summary", "career summary", "objective",
                "career objective", "profile", "about me", "professional profile"],
    "skills": ["skills", "technical skills", "core competencies", "technical proficiency",
               "technologies", "tech stack", "areas of expertise", "competencies",
               "skills & tools", "key skills", "technical expertise"],
    "experience": ["experience", "work experience", "professional experience",
                   "employment history", "work history", "career history",
                   "internship", "internships", "employment", "relevant experience"],
    "education": ["education", "academic background", "academics", "qualifications",
                  "educational qualifications", "academic qualifications"],
    "projects": ["projects", "personal projects", "academic projects", "key projects",
                 "selected projects", "project experience", "portfolio"],
    "certifications": ["certifications", "certificates", "licenses", "courses",
                       "certifications & courses", "professional development",
                       "training", "certification"],
    "achievements": ["achievements", "awards", "honors", "honours", "accomplishments",
                     "awards & achievements", "recognition", "extracurricular",
                     "activities", "leadership"],
    "publications": ["publications", "papers", "research", "patents"],
    "languages": ["languages", "language proficiency"],
}

# Reverse index: normalized header text -> section key
_HEADER_INDEX: dict[str, str] = {
    h.lower(): key for key, headers in SECTION_PATTERNS.items() for h in headers
}

DEGREE_PATTERNS: list[tuple[str, EducationLevel]] = [
    (r"\b(ph\.?\s?d|doctorate|doctoral)\b", EducationLevel.DOCTORATE),
    (r"\b(m\.?\s?tech|m\.?\s?e\b|master|m\.?\s?sc|m\.?\s?s\b|mba|m\.?\s?c\.?\s?a|post[\s-]?graduate)\b",
     EducationLevel.MASTERS),
    (r"\b(b\.?\s?tech|b\.?\s?e\b|bachelor|b\.?\s?sc|b\.?\s?s\b|b\.?\s?c\.?\s?a|b\.?\s?com|bba|under[\s-]?graduate)\b",
     EducationLevel.BACHELORS),
    (r"\b(diploma|polytechnic|associate degree)\b", EducationLevel.DIPLOMA),
    (r"\b(high school|hsc|ssc|12th|10th|senior secondary|intermediate)\b",
     EducationLevel.HIGH_SCHOOL),
]

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun",
     "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}

ACTION_VERBS = {
    "built", "designed", "developed", "implemented", "led", "created", "improved",
    "reduced", "increased", "automated", "deployed", "optimized", "architected",
    "delivered", "launched", "migrated", "engineered", "scaled", "shipped",
    "analyzed", "researched", "integrated", "refactored", "mentored", "owned",
    "established", "spearheaded", "streamlined", "trained", "evaluated",
}


# ==========================================================================
# Entry point
# ==========================================================================

def parse_resume(text: str, source_format: str = "txt") -> ParsedResume:
    sections = segment_sections(text)
    resume = ParsedResume(
        raw_text=text,
        source_format=source_format,
        sections=sections,
        word_count=len(text.split()),
    )

    resume.contact = extract_contact(text)

    tax = get_taxonomy()
    found = tax.extract_skills(text)
    resume.skills = sorted(found.keys())
    resume.skills_raw = sorted(set(found.values()))

    resume.education = extract_education(sections.get("education", ""), text)
    resume.highest_education = max(
        (e.level for e in resume.education), default=EducationLevel.NONE
    )

    resume.experience = extract_experience(sections.get("experience", ""))
    resume.total_experience_months = total_experience_months(resume.experience)

    resume.projects = extract_projects(sections.get("projects", ""))
    resume.certifications = extract_list_items(sections.get("certifications", ""))
    resume.achievements = extract_list_items(sections.get("achievements", ""))

    return resume


# ==========================================================================
# Section segmentation
# ==========================================================================

def segment_sections(text: str) -> dict[str, str]:
    """
    Split a resume into labeled sections.

    A line is a header if it matches a known header phrase AND looks structurally
    like a header (short, not a sentence). Requiring both cuts the main false
    positive: a summary line such as 'Led projects across three teams' contains
    'projects' but is 8 words long and ends mid-sentence.
    """
    lines = text.split("\n")
    marks: list[tuple[int, str]] = []

    for i, line in enumerate(lines):
        key = _match_header(line)
        if key:
            marks.append((i, key))

    if not marks:
        return {"_full": text}

    sections: dict[str, str] = {}
    if marks[0][0] > 0:
        sections["_header"] = "\n".join(lines[: marks[0][0]]).strip()

    for idx, (line_no, key) in enumerate(marks):
        end = marks[idx + 1][0] if idx + 1 < len(marks) else len(lines)
        body = "\n".join(lines[line_no + 1 : end]).strip()
        if body:
            # Repeated headers (e.g. two 'Experience' blocks) get concatenated.
            sections[key] = (sections.get(key, "") + "\n" + body).strip()

    return sections


def _match_header(line: str) -> str | None:
    stripped = line.strip()
    if not stripped or len(stripped) > 60:
        return None

    # Strip decoration: leading bullets/numbers, trailing colons, separator runs.
    cleaned = re.sub(r"^[\-\*\d\.\)\s]+", "", stripped)
    cleaned = re.sub(r"[:\-_=~\s]+$", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()

    if not cleaned or len(cleaned.split()) > 4:
        return None
    if cleaned.endswith((".", ",", ";")):
        return None

    if cleaned in _HEADER_INDEX:
        return _HEADER_INDEX[cleaned]

    # ALL-CAPS variants like 'WORK EXPERIENCE  ------'
    if stripped.isupper() and cleaned in _HEADER_INDEX:
        return _HEADER_INDEX[cleaned]
    return None


# ==========================================================================
# Contact
# ==========================================================================

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(
    r"(?:(?:\+|00)\d{1,3}[\s\-\.]?)?(?:\(\d{2,4}\)[\s\-\.]?)?\d{3,5}[\s\-\.]?\d{3,4}[\s\-\.]?\d{0,4}"
)
LINKEDIN_RE = re.compile(r"(?:https?://)?(?:www\.)?linkedin\.com/(?:in|pub)/[A-Za-z0-9\-_%]+", re.I)
GITHUB_RE = re.compile(r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9\-_]+", re.I)
URL_RE = re.compile(r"(?:https?://)?(?:www\.)?[A-Za-z0-9\-]+\.[A-Za-z]{2,}(?:/[^\s,;|]*)?")


def extract_contact(text: str) -> ContactInfo:
    c = ContactInfo()
    head = "\n".join(text.split("\n")[:12])   # contact info lives at the top

    if m := EMAIL_RE.search(text):
        c.email = m.group(0)
    if m := LINKEDIN_RE.search(text):
        c.linkedin = _https(m.group(0))
    if m := GITHUB_RE.search(text):
        c.github = _https(m.group(0))

    c.phone = _find_phone(head) or _find_phone(text)
    c.name = _find_name(text, c.email)

    # Portfolio = any other URL that isn't a known social/email domain.
    skip = ("linkedin.com", "github.com", "gmail.com", "yahoo.", "outlook.",
            "hotmail.", "example.com")
    for m in URL_RE.finditer(head):
        url = m.group(0)
        if any(s in url.lower() for s in skip) or "@" in url:
            continue
        if "." in url and not url.lower().endswith((".pdf", ".docx", ".png", ".jpg")):
            c.portfolio = _https(url)
            break

    return c


def _find_phone(text: str) -> str | None:
    for m in PHONE_RE.finditer(text):
        raw = m.group(0).strip()
        digits = re.sub(r"\D", "", raw)
        if not (10 <= len(digits) <= 15):
            continue
        # Reject year ranges and CGPA-like numbers that slipped through.
        if re.fullmatch(r"(19|20)\d{2}\s*[-\u2013]\s*(19|20)\d{2}", raw):
            continue
        return raw
    return None


def _find_name(text: str, email: str | None) -> str | None:
    """
    Try spaCy PERSON on the header block; fall back to a shape heuristic.
    The fallback handles the common resume convention of the name on line 1,
    often in caps, with no digits or '@'.
    """
    lines = [ln.strip() for ln in text.split("\n")[:8] if ln.strip()]

    try:                                                      # optional dependency
        import spacy
        nlp = _load_spacy()
        if nlp:
            doc = nlp("\n".join(lines))
            for ent in doc.ents:
                if ent.label_ == "PERSON" and 1 < len(ent.text.split()) <= 4:
                    return ent.text.strip()
    except Exception:                                          # noqa: BLE001
        pass

    for line in lines:
        if "@" in line or re.search(r"\d{4}", line):
            continue
        if _match_header(line):
            continue
        words = line.replace(",", " ").split()
        if not (1 < len(words) <= 4):
            continue
        alpha = [w for w in words if re.fullmatch(r"[A-Za-z\.\-']+", w)]
        if len(alpha) != len(words):
            continue
        if line.isupper() or all(w[0].isupper() for w in alpha):
            return " ".join(words).title() if line.isupper() else line

    if email:                                                  # last resort
        local = re.split(r"[._\-0-9]+", email.split("@")[0])
        parts = [p for p in local if len(p) > 1]
        if parts:
            return " ".join(p.capitalize() for p in parts)
    return None


_SPACY_CACHE: list = []


def _load_spacy():
    if _SPACY_CACHE:
        return _SPACY_CACHE[0]
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer", "tagger"])
    except Exception:                                          # noqa: BLE001
        nlp = None
    _SPACY_CACHE.append(nlp)
    return nlp


def _https(url: str) -> str:
    return url if url.startswith("http") else "https://" + url.lstrip("/")


# ==========================================================================
# Education
# ==========================================================================

def extract_education(section: str, full_text: str) -> list[EducationEntry]:
    """Parse the education section; fall back to a full-text scan if absent."""
    text = section or full_text
    entries: list[EducationEntry] = []

    blocks = [b for b in re.split(r"\n\s*\n", text) if b.strip()] or [text]
    for block in blocks:
        for line_group in _group_lines(block):
            level = _degree_level(line_group)
            if level == EducationLevel.NONE:
                continue
            entry = EducationEntry(
                degree_raw=_first_line(line_group),
                level=level,
                field_of_study=_field_of_study(line_group),
                institution=_institution(line_group),
                score_raw=_academic_score(line_group),
            )
            years = re.findall(r"\b(19[89]\d|20[0-4]\d)\b", line_group)
            if years:
                entry.start_year = int(years[0])
                entry.end_year = int(years[-1]) if len(years) > 1 else int(years[0])
            entries.append(entry)

    # Deduplicate on (level, institution) — multi-line blocks can double-fire.
    seen, unique = set(), []
    for e in entries:
        key = (e.level, (e.institution or "").lower()[:30])
        if key not in seen:
            seen.add(key)
            unique.append(e)
    return unique


def _first_line(text: str) -> str:
    for line in text.split("\n"):
        if line.strip():
            return line.strip()[:150]
    return ""


def _group_lines(block: str, window: int = 3) -> list[str]:
    """Education entries span 1-3 lines; slide a window so we see them together."""
    lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
    return ["\n".join(lines[i : i + window]) for i in range(len(lines))] or [block]


def _degree_level(text: str) -> EducationLevel:
    low = text.lower()
    for pattern, level in DEGREE_PATTERNS:      # ordered highest -> lowest
        if re.search(pattern, low):
            return level
    return EducationLevel.NONE


def _field_of_study(text: str) -> str | None:
    """
    'Bachelor of Engineering in Electronics' -> 'Electronics'.
    'in' is tried before 'of' because degree names themselves follow 'of'
    ('Bachelor OF Engineering'), while the discipline follows 'in'.
    """
    for connector in (r"\bin\b", r"\bof\b", ","):
        m = re.search(
            connector + r"\s+([A-Za-z&\s]{4,50}?)(?:\s*[,\|\(\n]|\s+\d{4}|$)", text, re.I
        )
        if not m:
            continue
        field = m.group(1).strip(" ,-")
        field = re.sub(r"^(engineering|science|technology|arts|commerce)\s+in\s+", "", field, flags=re.I)
        if 3 < len(field) < 50 and not re.search(
            r"\b(university|college|institute|school)\b", field, re.I
        ):
            return field
    return None


def _institution(text: str) -> str | None:
    for line in text.split("\n"):
        if re.search(r"\b(university|college|institute|school|academy|iit|nit|iiit)\b", line, re.I):
            cleaned = re.sub(r"\b(19|20)\d{2}\b", "", line)
            cleaned = re.sub(r"[\|\u2022\-]{2,}", " ", cleaned)
            return re.sub(r"\s{2,}", " ", cleaned).strip(" ,-|")
    return None


def _academic_score(text: str) -> str | None:
    if m := re.search(r"\b(\d{1,2}\.\d{1,2})\s*(?:/\s*10)?\s*(?:cgpa|gpa)\b", text, re.I):
        return f"{m.group(1)} CGPA"
    if m := re.search(r"\b(?:cgpa|gpa)\s*[:\-]?\s*(\d{1,2}\.\d{1,2})", text, re.I):
        return f"{m.group(1)} CGPA"
    if m := re.search(r"\b(\d{2,3}(?:\.\d+)?)\s*%", text):
        return f"{m.group(1)}%"
    return None


# ==========================================================================
# Experience
# ==========================================================================

DATE_RANGE_RE = re.compile(
    r"(?P<start>(?:[A-Za-z]{3,9}\.?\s*)?(?:19|20)\d{2})"
    r"\s*(?:-|to|until|through|\u2013|\u2014)\s*"
    r"(?P<end>(?:[A-Za-z]{3,9}\.?\s*)?(?:19|20)\d{2}|present|current|now|till date|ongoing)",
    re.I,
)


def extract_experience(section: str) -> list[ExperienceEntry]:
    if not section.strip():
        return []

    lines = [ln for ln in section.split("\n") if ln.strip()]
    entries: list[ExperienceEntry] = []
    current: ExperienceEntry | None = None

    for line in lines:
        stripped = line.strip()
        is_bullet = bool(re.match(r"^[\-\*\u2022]\s*", stripped))
        has_date = bool(DATE_RANGE_RE.search(stripped))

        # A new entry starts at a non-bullet line carrying a date range,
        # or a non-bullet line that looks like a title when none is open.
        if not is_bullet and (has_date or current is None):
            if current is not None and (current.bullets or current.title):
                entries.append(current)
            current = ExperienceEntry()
            _fill_entry_header(current, stripped)
        elif is_bullet and current is not None:
            current.bullets.append(re.sub(r"^[\-\*\u2022]\s*", "", stripped))
        elif current is not None:
            # Continuation line: may hold the org or the date range.
            if has_date and not current.start:
                _fill_entry_header(current, stripped)
            elif not current.organization and len(stripped) < 90:
                current.organization = _clean_org(stripped)

    if current is not None and (current.bullets or current.title):
        entries.append(current)

    for e in entries:
        e.months = _months_between(e.start, e.end)
        blob = f"{e.title or ''} {' '.join(e.bullets)}".lower()
        e.is_internship = bool(re.search(r"\b(intern|internship|trainee|apprentice)\b", blob))

    return [e for e in entries if e.title or e.bullets]


def _fill_entry_header(entry: ExperienceEntry, line: str) -> None:
    if m := DATE_RANGE_RE.search(line):
        entry.start = _norm_month(m.group("start"))
        entry.end = _norm_month(m.group("end"))
        line = line[: m.start()] + " " + line[m.end() :]

    parts = [p.strip(" ,-|\u2022") for p in re.split(r"\s*[\|\u2022]\s*|\s+at\s+|,\s+", line) if p.strip(" ,-|\u2022")]
    if parts:
        entry.title = entry.title or parts[0][:120]
    if len(parts) > 1:
        entry.organization = entry.organization or _clean_org(parts[1])


def _clean_org(text: str) -> str | None:
    cleaned = re.sub(r"\b(19|20)\d{2}\b", "", text)
    cleaned = re.sub(r"[\|\u2022]", " ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,-|")
    return cleaned[:120] or None


def _norm_month(token: str) -> str:
    """'Jan 2023' / '2023' / 'Present' -> 'YYYY-MM' or 'present'."""
    token = token.strip().lower()
    if re.search(r"present|current|now|till date|ongoing", token):
        return "present"
    year_m = re.search(r"(19|20)\d{2}", token)
    if not year_m:
        return token
    year = year_m.group(0)
    month = 1
    if mon_m := re.match(r"([a-z]{3,9})", token):
        month = MONTHS.get(mon_m.group(1)[:3], 1)
    return f"{year}-{month:02d}"


def _months_between(start: str | None, end: str | None) -> int:
    if not start or not re.match(r"^\d{4}-\d{2}$", start):
        return 0
    sy, sm = int(start[:4]), int(start[5:7])

    if end == "present" or not end:
        today = date.today()
        ey, em = today.year, today.month
    elif re.match(r"^\d{4}-\d{2}$", end):
        ey, em = int(end[:4]), int(end[5:7])
    else:
        return 0

    months = (ey - sy) * 12 + (em - sm)
    return max(0, min(months, 720))          # clamp: guards against OCR year errors


def total_experience_months(entries: list[ExperienceEntry]) -> int:
    """
    Union of date ranges, not a naive sum — overlapping roles (a job held while
    interning elsewhere) must not double-count.
    """
    intervals: list[tuple[int, int]] = []
    today = date.today()

    for e in entries:
        if not e.start or not re.match(r"^\d{4}-\d{2}$", e.start):
            continue
        s = int(e.start[:4]) * 12 + int(e.start[5:7])
        if e.end == "present" or not e.end:
            t = today.year * 12 + today.month
        elif re.match(r"^\d{4}-\d{2}$", e.end):
            t = int(e.end[:4]) * 12 + int(e.end[5:7])
        else:
            continue
        if t > s:
            intervals.append((s, t))

    if not intervals:
        return 0

    intervals.sort()
    merged = [list(intervals[0])]
    for s, t in intervals[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], t)
        else:
            merged.append([s, t])
    return sum(t - s for s, t in merged)


# ==========================================================================
# Projects / certifications / achievements
# ==========================================================================

def extract_projects(section: str) -> list[ProjectEntry]:
    if not section.strip():
        return []

    tax = get_taxonomy()
    projects: list[ProjectEntry] = []

    # Blank lines are the reliable delimiter. Only fall back to "capitalized
    # short line starts a new project" when the author used no blank lines --
    # otherwise every capitalized continuation sentence spawns a fake project.
    blocks = [b for b in re.split(r"\n\s*\n", section) if b.strip()]
    if len(blocks) <= 1:
        blocks = [b for b in re.split(r"\n(?=[A-Z][^\n.]{2,60}(?:\n|$))", section) if b.strip()]

    for block in blocks:
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        title = re.sub(r"^[\-\*\u2022]\s*", "", lines[0])
        title = re.split(r"\s*[\|\u2013\u2014]\s*|\s*[-]{2}\s*", title)[0].strip(" :-")
        body = "\n".join(lines[1:]) if len(lines) > 1 else ""

        url = None
        if m := URL_RE.search(block):
            if "." in m.group(0):
                url = _https(m.group(0))

        projects.append(ProjectEntry(
            name=title[:120] or None,
            description=body[:1200],
            tech=sorted(tax.extract_skills(block).keys()),
            url=url,
        ))

    return [p for p in projects if p.name]


def extract_list_items(section: str) -> list[str]:
    """Pull discrete items from a bullet/line-delimited section."""
    if not section.strip():
        return []
    items: list[str] = []
    for line in section.split("\n"):
        cleaned = re.sub(r"^[\-\*\u2022\d\.\)\s]+", "", line).strip(" ,;")
        if 3 < len(cleaned) < 250:
            items.append(cleaned)
    # Preserve order, drop duplicates.
    return list(dict.fromkeys(items))
