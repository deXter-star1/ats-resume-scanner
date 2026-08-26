"""
Match engine: resolve every JD requirement against the resume.

For each JD skill we search the resume's skill set for the *best available*
satisfaction, in strict priority order:

    exact (1.00) > fuzzy (0.85) > child (0.60) > parent (0.40) > sibling (0.25)

Best-available matters. If a JD wants Python and the resume lists both Python
and Django, the result must be an exact match, not a child match -- so we score
every candidate and keep the maximum rather than returning the first hit.

Everything here is deterministic. Same inputs, same outputs, every run.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

from .models import JDSkill, MatchType, ParsedJD, ParsedResume, SkillImportance
from .models import SkillMatch
from .taxonomy import CREDIT, credit_for, get_taxonomy

FUZZY_THRESHOLD = 88          # 0-100; below this a near-miss is not a match

# Relation name -> MatchType, kept in priority order (best first).
_RELATION_ORDER: list[tuple[str, MatchType]] = [
    ("exact", MatchType.EXACT),
    ("child", MatchType.CHILD),
    ("parent", MatchType.PARENT),
    ("sibling", MatchType.SIBLING),
]

# --------------------------------------------------------------------------
# Fuzzy backend: rapidfuzz if present, difflib otherwise. Both are
# deterministic; rapidfuzz is just faster.
# --------------------------------------------------------------------------

try:
    from rapidfuzz import fuzz as _rf

    def _ratio(a: str, b: str) -> float:
        return float(_rf.ratio(a, b))

    FUZZY_BACKEND = "rapidfuzz"
except ImportError:                                            # pragma: no cover

    def _ratio(a: str, b: str) -> float:
        return SequenceMatcher(None, a, b).ratio() * 100.0

    FUZZY_BACKEND = "difflib"


# ==========================================================================
# Skill matching
# ==========================================================================

def match_skills(resume: ParsedResume, jd: ParsedJD) -> list[SkillMatch]:
    """Resolve every JD skill (required + preferred) against the resume."""
    tax = get_taxonomy()
    resume_skills = set(resume.skills)
    evidence_index = _build_evidence_index(resume)

    results: list[SkillMatch] = []
    for jd_skill in jd.all_skills:
        results.append(
            _match_one(jd_skill, resume_skills, evidence_index, tax)
        )
    return results


def _match_one(jd_skill: JDSkill, resume_skills: set[str],
               evidence_index: dict[str, str], tax) -> SkillMatch:
    required_id = jd_skill.skill_id
    display = tax.display(required_id)

    best: tuple[float, MatchType, str | None, str | None] = (
        0.0, MatchType.MISSING, None, None
    )

    # sorted(), not set iteration: equal-credit ties must resolve the same way
    # on every run, or the ATS score consistency test fails intermittently.
    for candidate in sorted(resume_skills):
        relation, distance = tax.relation_distance(required_id, candidate)
        if relation is None:
            continue
        match_type = dict(_RELATION_ORDER).get(relation)
        if match_type is None:
            continue
        credit = credit_for(relation, distance)
        if credit > best[0]:
            best = (credit, match_type,
                    tax.display(candidate),
                    _relation_note(relation, display, tax.display(candidate), distance))

    # Fuzzy is a last resort: it only fires if nothing structural matched, and
    # it exists to absorb typos ('Kubernets') and spacing drift, not to invent
    # relationships between unrelated technologies.
    if best[1] is MatchType.MISSING:
        fuzzy = _best_fuzzy(display, resume_skills, tax)
        if fuzzy:
            surface, score = fuzzy
            best = (CREDIT["fuzzy"], MatchType.FUZZY, surface,
                    f"Near-textual match to '{surface}' ({score:.0f}% similar); "
                    f"verify this is the same technology.")

    credit, match_type, evidence, note = best
    if match_type is MatchType.MISSING:
        note = f"No evidence of {display} or any closely related technology in the resume."

    return SkillMatch(
        skill_id=required_id,
        display=display,
        importance=jd_skill.importance,
        match_type=match_type,
        credit=credit,
        evidence=evidence_index.get(evidence.lower()) if evidence else None,
        note=note,
    )


def _relation_note(relation: str, required: str, found: str, distance: int = 1) -> str:
    if relation == "exact":
        return f"{required} found directly in the resume."
    if relation == "child":
        return (f"{found} implies working knowledge of {required}, "
                f"but {required} is not named explicitly.")
    if relation == "parent":
        hops = "" if distance <= 1 else f" ({distance} levels broader)"
        return (f"Resume shows {found}, the broader area {required} sits in{hops}. "
                f"This is weaker evidence than naming {required} directly.")
    if relation == "sibling":
        return (f"{found} is a comparable technology in the same category as "
                f"{required}; the skills usually transfer.")
    return ""


def _best_fuzzy(required_display: str, resume_skills: set[str],
                tax) -> tuple[str, float] | None:
    """Highest-scoring surface match above threshold, or None."""
    target = _norm(required_display)
    if len(target) < 3:                # never fuzzy-match 'C', 'R', 'Go'
        return None

    best_surface, best_score = None, 0.0
    for candidate in sorted(resume_skills):
        cand_display = tax.display(candidate)
        if len(cand_display) < 3:
            continue
        score = _ratio(target, _norm(cand_display))
        if score > best_score:
            best_surface, best_score = cand_display, score

    if best_surface and best_score >= FUZZY_THRESHOLD:
        return best_surface, best_score
    return None


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _build_evidence_index(resume: ParsedResume) -> dict[str, str]:
    """
    Map a skill's display name to the resume line that mentions it, so the
    report can show *where* a match came from instead of asserting it.
    """
    index: dict[str, str] = {}
    tax = get_taxonomy()

    for line in resume.raw_text.split("\n"):
        line = line.strip()
        if not line or len(line) > 300:
            continue
        for sid in tax.extract_skills(line):
            key = tax.display(sid).lower()
            if key not in index:
                index[key] = line[:200]
    return index


# ==========================================================================
# Bucketing
# ==========================================================================

def bucket_matches(
    matches: list[SkillMatch],
) -> tuple[list[SkillMatch], list[SkillMatch], list[SkillMatch]]:
    """
    Split into (matched, partially_matched, missing).

    Fuzzy counts as matched because it represents the same technology spelled
    differently. Child/parent/sibling are genuinely partial: a real human
    reviewer would call them "related but not the same".
    """
    matched, partial, missing = [], [], []
    for m in matches:
        if m.match_type in (MatchType.EXACT, MatchType.FUZZY):
            matched.append(m)
        elif m.match_type is MatchType.MISSING:
            missing.append(m)
        else:
            partial.append(m)

    # Required-before-preferred, then strongest credit first, then alphabetical.
    def sort_key(m: SkillMatch):
        return (0 if m.importance is SkillImportance.REQUIRED else 1,
                -m.credit, m.display.lower())

    return (sorted(matched, key=sort_key),
            sorted(partial, key=sort_key),
            sorted(missing, key=sort_key))


# ==========================================================================
# Keyword matching
# ==========================================================================

def match_keywords(
    resume: ParsedResume, jd: ParsedJD
) -> tuple[list[str], list[str], float]:
    """
    Check JD keywords against resume text.
    Returns (present, missing, coverage_ratio).

    Matching is substring-on-normalized-text with word boundaries, and it
    accepts a singular/plural swap so 'stakeholder' satisfies 'stakeholders'.
    """
    if not jd.keywords:
        return [], [], 1.0

    haystack = " " + re.sub(r"\s+", " ", resume.raw_text.lower()) + " "
    present, missing = [], []

    for keyword in jd.keywords:
        if _keyword_in(keyword, haystack):
            present.append(keyword)
        else:
            missing.append(keyword)

    coverage = len(present) / len(jd.keywords)
    return present, missing, coverage


def _keyword_in(keyword: str, haystack: str) -> bool:
    variants = {keyword.lower()}
    kw = keyword.lower()

    # Cheap morphological variants -- avoids a stemmer dependency while
    # catching the plural/singular mismatch that causes most false misses.
    if kw.endswith("s"):
        variants.add(kw[:-1])
    else:
        variants.add(kw + "s")
    if kw.endswith("y"):
        variants.add(kw[:-1] + "ies")
    if kw.endswith("ing") and len(kw) > 5:
        variants.add(kw[:-3])
        variants.add(kw[:-3] + "e")

    for variant in variants:
        if re.search(r"(?<![a-z0-9])" + re.escape(variant) + r"(?![a-z0-9])", haystack):
            return True
    return False
