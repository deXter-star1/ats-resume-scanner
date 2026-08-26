"""
Resume quality analysis: readability, structure, grammar, formatting.

On grammar: language_tool_python is the obvious choice and is deliberately not
used. It requires a Java runtime plus a ~200MB download, and it is tuned for
prose -- run it on resume bullets and it flags every headline-style fragment
("Built pipeline reducing latency 40%") as a sentence error. That is noise, not
signal.

What is implemented instead is a rule set targeting the mistakes that actually
cost candidates interviews: first-person pronouns, passive constructions,
responsibility-language instead of achievement-language, tense drift inside a
single role, and unquantified bullets. Every rule is explainable and points at
the offending text.
"""
from __future__ import annotations

import re

from .models import ParsedResume, QualityReport
from .resume_parser import ACTION_VERBS

# --------------------------------------------------------------------------
# Rule vocabulary
# --------------------------------------------------------------------------

FIRST_PERSON = re.compile(r"(?<![a-z])(i|me|my|mine|myself)(?![a-z])", re.I)

PASSIVE_HINTS = re.compile(
    r"\b(was|were|been|being|is|are)\s+\w+(?:ed|en)\b(?:\s+by\b)?", re.I)

WEAK_PHRASES = {
    "responsible for": "Replace with the achievement itself: 'Owned X' or 'Built X'.",
    "duties included": "Lead with what you accomplished, not what you were assigned.",
    "worked on": "Say what you did: built, designed, shipped, debugged.",
    "helped with": "Claim your specific contribution instead of a supporting role.",
    "assisted in": "State the part you owned.",
    "participated in": "Name your actual contribution.",
    "familiar with": "Either you used it (say how) or drop it.",
    "exposure to": "Weak signal. Show a project where you applied it.",
    "involved in": "Describe your specific role.",
    "tasked with": "Describe the outcome, not the assignment.",
    "hard working": "Unverifiable adjective. Replace with evidence.",
    "team player": "Unverifiable adjective. Show collaboration through an example.",
    "detail oriented": "Unverifiable adjective. Show it through precise, quantified work.",
    "go-getter": "Unverifiable adjective. Remove.",
    "think outside the box": "Cliche. Remove.",
    "results driven": "Unverifiable adjective. Show the results instead.",
}

PAST_TENSE = re.compile(
    r"\b(built|designed|developed|implemented|led|created|improved|reduced|increased|"
    r"automated|deployed|optimized|architected|delivered|launched|migrated|engineered|"
    r"scaled|shipped|analyzed|researched|integrated|refactored|mentored|owned|trained|"
    r"established|streamlined|managed|wrote|achieved|conducted)\b", re.I)

PRESENT_TENSE = re.compile(
    r"\b(build|design|develop|implement|lead|create|improve|reduce|increase|automate|"
    r"deploy|optimize|architect|deliver|launch|migrate|engineer|scale|ship|analyze|"
    r"research|integrate|refactor|mentor|own|train|establish|streamline|manage|write|"
    r"achieve|conduct)\b", re.I)

QUANTIFIER = re.compile(
    r"(\d+\s*%|\d+\s*x\b|\$\s*[\d,]+|₹\s*[\d,]+|\b\d[\d,]*\s*(?:k|m|bn|million|billion|"
    r"users|customers|requests|records|rows|tickets|hours|days|weeks|months|ms|seconds|"
    r"queries|models|tests|files|images)\b|\b\d+(?:\.\d+)?\s*(?:gb|mb|tb|qps|rps)\b|\b\d+(?:\.\d+)?x\b)",
    re.I)

EXPECTED_SECTIONS = ["skills", "experience", "education", "projects"]
BONUS_SECTIONS = ["summary", "certifications", "achievements"]

IDEAL_WORD_RANGE = (350, 850)


# ==========================================================================
# Entry point
# ==========================================================================

def analyze_quality(resume: ParsedResume) -> QualityReport:
    report = QualityReport(word_count=resume.word_count)

    bullets = _collect_bullets(resume)
    report.action_verb_ratio = _action_verb_ratio(bullets)
    report.quantified_bullet_ratio = _quantified_ratio(bullets)

    report.readability_score, report.readability_grade = _readability(resume.raw_text)
    report.structure_score = _structure(resume, report)
    report.grammar_score = _grammar(resume, bullets, report)
    report.formatting_score = _formatting(resume, bullets, report)

    _add_strengths(resume, report, bullets)
    return report


# ==========================================================================
# Structure
# ==========================================================================

def _structure(resume: ParsedResume, report: QualityReport) -> float:
    present = [s for s in EXPECTED_SECTIONS if resume.sections.get(s)]
    missing = [s for s in EXPECTED_SECTIONS if not resume.sections.get(s)]
    bonus = [s for s in BONUS_SECTIONS if resume.sections.get(s)]

    report.sections_present = present + bonus
    report.sections_missing = missing

    score = 100.0
    for section in missing:
        # Projects are optional for experienced candidates but critical for
        # freshers, who have nothing else to demonstrate capability with.
        if section == "projects":
            penalty = 25.0 if resume.total_experience_months < 12 else 10.0
        elif section == "experience":
            penalty = 20.0 if resume.projects else 30.0
        else:
            penalty = 20.0
        score -= penalty
        report.issues.append(
            f"Missing a clearly labelled '{section.title()}' section. ATS parsers "
            f"rely on standard headings to route content."
        )

    score += min(9.0, 3.0 * len(bonus))

    if not resume.contact.email:
        score -= 15.0
        report.issues.append("No email address detected. This alone can disqualify a resume.")
    if not resume.contact.phone:
        score -= 5.0
        report.issues.append("No phone number detected.")
    if not (resume.contact.linkedin or resume.contact.github or resume.contact.portfolio):
        score -= 5.0
        report.issues.append(
            "No LinkedIn, GitHub or portfolio link found. For technical roles a "
            "code link is close to mandatory."
        )

    return _clamp(score)


# ==========================================================================
# Grammar / language rules
# ==========================================================================

def _grammar(resume: ParsedResume, bullets: list[str], report: QualityReport) -> float:
    score = 100.0
    text = resume.raw_text

    # 1. First-person pronouns
    pronouns = FIRST_PERSON.findall(text)
    if pronouns:
        score -= min(15.0, 3.0 * len(pronouns))
        report.issues.append(
            f"Uses first-person pronouns {len(pronouns)} time(s). Resume convention "
            f"is to drop them: 'Built the pipeline', not 'I built the pipeline'."
        )

    # 2. Weak / responsibility language
    low = text.lower()
    for phrase, fix in WEAK_PHRASES.items():
        count = low.count(phrase)
        if count:
            score -= min(10.0, 4.0 * count)
            report.issues.append(f"Contains '{phrase}' ({count}x). {fix}")

    # 3. Passive voice
    passive = [m.group(0) for m in PASSIVE_HINTS.finditer(text)]
    if len(passive) > 2:
        score -= min(12.0, 2.0 * len(passive))
        report.issues.append(
            f"{len(passive)} likely passive constructions (e.g. '{passive[0]}'). "
            f"Active voice reads stronger and shorter."
        )

    # 4. Tense drift within a single role
    for entry in resume.experience:
        if len(entry.bullets) < 2:
            continue
        past = sum(1 for b in entry.bullets if PAST_TENSE.search(b))
        present = sum(1 for b in entry.bullets if PRESENT_TENSE.search(b))
        if past and present and min(past, present) >= 1 and past + present >= 3:
            score -= 6.0
            report.issues.append(
                f"Mixed verb tense within '{entry.title or 'a role'}' "
                f"({past} past, {present} present). Use present tense for a current "
                f"role and past tense for finished ones, consistently."
            )
            break

    # 5. Over-long bullets
    long_bullets = [b for b in bullets if len(b.split()) > 35]
    if long_bullets:
        score -= min(10.0, 3.0 * len(long_bullets))
        report.issues.append(
            f"{len(long_bullets)} bullet(s) exceed 35 words. Recruiters scan; "
            f"aim for one line, two at most."
        )

    # 6. Repeated openers
    openers = [b.split()[0].lower() for b in bullets if b.split()]
    repeated = {w: openers.count(w) for w in set(openers) if openers.count(w) >= 3}
    if repeated:
        worst = max(repeated.items(), key=lambda kv: kv[1])
        score -= min(8.0, 2.0 * worst[1])
        report.issues.append(
            f"'{worst[0].title()}' opens {worst[1]} bullets. Vary the verbs so the "
            f"bullets do not blur together."
        )

    return _clamp(score)


# ==========================================================================
# Formatting
# ==========================================================================

def _formatting(resume: ParsedResume, bullets: list[str], report: QualityReport) -> float:
    score = 100.0
    words = resume.word_count
    lo, hi = IDEAL_WORD_RANGE

    if words < lo:
        score -= min(25.0, (lo - words) / 12.0)
        report.issues.append(
            f"Resume is short at {words} words. Under {lo} usually means the "
            f"experience and projects are under-described."
        )
    elif words > hi:
        score -= min(20.0, (words - hi) / 30.0)
        report.issues.append(
            f"Resume is long at {words} words. Over {hi} generally means more than "
            f"one page, which most fresher pipelines do not read past."
        )

    if not bullets:
        score -= 20.0
        report.issues.append(
            "No bullet points detected. Dense paragraphs are hard to scan and "
            "parse; convert responsibilities into bullets."
        )

    if bullets and _quantified_ratio(bullets) < 0.25:
        score -= 15.0
        report.issues.append(
            f"Only {_quantified_ratio(bullets):.0%} of bullets contain a number. "
            f"Quantified claims ('cut triage time 40%', 'evaluated on 50 tickets') "
            f"are the single highest-leverage resume edit."
        )

    if bullets and _action_verb_ratio(bullets) < 0.5:
        score -= 10.0
        report.issues.append(
            f"Only {_action_verb_ratio(bullets):.0%} of bullets open with a strong "
            f"action verb. Start each bullet with one."
        )

    # Dates present on roles
    dated = sum(1 for e in resume.experience if e.start)
    if resume.experience and dated < len(resume.experience):
        score -= 8.0
        report.issues.append(
            f"{len(resume.experience) - dated} role(s) have no parseable date range. "
            f"ATS software uses dates to compute your years of experience."
        )

    # Contact block should be near the top
    if resume.contact.email and resume.contact.email not in "\n".join(
        resume.raw_text.split("\n")[:12]
    ):
        score -= 6.0
        report.issues.append(
            "Contact details do not appear near the top. Some parsers only scan "
            "the header region for them."
        )

    return _clamp(score)


# ==========================================================================
# Readability
# ==========================================================================

def _readability(text: str) -> tuple[float, float]:
    """
    Returns (normalized_0_100, flesch_kincaid_grade).

    Resumes are not prose, so raw Flesch Reading Ease is misleading -- dense
    noun phrases tank it by design. What is scored instead is grade level, with
    grades 9-13 treated as ideal: technical enough to be precise, plain enough
    to be skimmed by a non-technical recruiter.
    """
    try:
        import textstat
        grade = float(textstat.flesch_kincaid_grade(text))
    except Exception:                                          # noqa: BLE001
        grade = _flesch_kincaid_fallback(text)

    grade = max(0.0, min(25.0, grade))

    if 9.0 <= grade <= 13.0:
        normalized = 100.0
    elif grade < 9.0:
        normalized = 100.0 - (9.0 - grade) * 6.0
    else:
        normalized = 100.0 - (grade - 13.0) * 7.0

    return round(_clamp(normalized), 2), round(grade, 2)


def _flesch_kincaid_fallback(text: str) -> float:
    """0.39*(words/sentences) + 11.8*(syllables/words) - 15.59"""
    sentences = [s for s in re.split(r"[.!?\n]+", text) if s.strip()]
    words = re.findall(r"[A-Za-z]+", text)
    if not sentences or not words:
        return 0.0
    syllables = sum(_count_syllables(w) for w in words)
    return (0.39 * (len(words) / len(sentences))
            + 11.8 * (syllables / len(words)) - 15.59)


def _count_syllables(word: str) -> int:
    word = word.lower()
    vowels = "aeiouy"
    count, prev_vowel = 0, False
    for ch in word:
        is_vowel = ch in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    if word.endswith("e") and count > 1:
        count -= 1
    return max(1, count)


# ==========================================================================
# Helpers
# ==========================================================================

def _collect_bullets(resume: ParsedResume) -> list[str]:
    bullets: list[str] = []
    for entry in resume.experience:
        bullets.extend(entry.bullets)

    for key in ("projects", "achievements"):
        body = resume.sections.get(key, "")
        for line in body.split("\n"):
            line = line.strip()
            if re.match(r"^[\-\*\u2022]", line):
                cleaned = re.sub(r"^[\-\*\u2022]\s*", "", line)
                if len(cleaned.split()) >= 3:
                    bullets.append(cleaned)
    return bullets


def _action_verb_ratio(bullets: list[str]) -> float:
    if not bullets:
        return 0.0
    hits = sum(1 for b in bullets
               if b.split() and b.split()[0].lower().strip(",.") in ACTION_VERBS)
    return round(hits / len(bullets), 4)


def _quantified_ratio(bullets: list[str]) -> float:
    if not bullets:
        return 0.0
    return round(sum(1 for b in bullets if QUANTIFIER.search(b)) / len(bullets), 4)


def _add_strengths(resume: ParsedResume, report: QualityReport, bullets: list[str]) -> None:
    if report.quantified_bullet_ratio >= 0.4:
        report.strengths.append(
            f"{report.quantified_bullet_ratio:.0%} of bullets are quantified, "
            f"which is well above typical."
        )
    if report.action_verb_ratio >= 0.6:
        report.strengths.append(
            f"{report.action_verb_ratio:.0%} of bullets open with a strong action verb."
        )
    if len(resume.skills) >= 12:
        report.strengths.append(
            f"{len(resume.skills)} distinct recognized skills give the resume broad "
            f"keyword surface area."
        )
    if resume.projects:
        deployed = [p for p in resume.projects if p.url]
        if deployed:
            report.strengths.append(
                f"{len(deployed)} project(s) include a live link, which is strong "
                f"evidence of shipped work."
            )
    if resume.contact.github:
        report.strengths.append("GitHub profile is present and linked.")
    if IDEAL_WORD_RANGE[0] <= resume.word_count <= IDEAL_WORD_RANGE[1]:
        report.strengths.append(
            f"Length is well judged at {resume.word_count} words."
        )
    if resume.certifications:
        report.strengths.append(
            f"{len(resume.certifications)} certification(s) listed."
        )


def _clamp(value: float) -> float:
    return round(max(0.0, min(100.0, value)), 2)
