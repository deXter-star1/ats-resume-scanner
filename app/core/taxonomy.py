"""
Skill taxonomy: canonical skills, aliases, parent/child links, sibling pools.

This module answers three questions the rest of the system depends on:
  1. Which canonical skills appear in this blob of text?   -> extract_skills()
  2. What is the canonical id for this surface string?     -> resolve()
  3. How is skill A related to skill B?                    -> relation()

Relation drives partial credit, which is what makes "partially matched skills"
a defined concept rather than a fuzzy-string guess.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "skills.json"

# Partial-credit weights. Tuned so that a parent-for-child substitution is worth
# more than a sibling substitution, and neither approaches an exact match.
CREDIT = {
    "exact": 1.00,
    "child": 0.60,    # JD wants Python, resume shows Django -> strong implication
    "parent": 0.40,   # JD wants Django, resume shows Python -> weaker implication
    "sibling": 0.25,  # JD wants PostgreSQL, resume shows MySQL -> transferable
    "fuzzy": 0.85,    # typo / spacing variant
}

# Each extra hop up or down the tree multiplies credit by this. At distance 3 a
# parent match is worth 0.40 * 0.6^2 = 0.14, which correctly falls below a
# sibling match -- so "resume lists LangChain" beats "resume mentions ML"
# as evidence for LlamaIndex.
DISTANCE_DECAY = 0.6

# Matches http(s) URLs, www-prefixed hosts, and bare 'domain.tld/path' forms.
# Replaced with spaces (not removed) so match offsets stay aligned.
_URL_MASK = re.compile(
    r"(?:https?://|www\.)\S+"
    r"|\b[A-Za-z0-9\-]+\.(?:com|org|net|io|dev|ai|co|in|edu|gov|app|me)\b(?:/\S*)?",
    re.IGNORECASE,
)


def credit_for(relation: str, distance: int = 1) -> float:
    """Partial credit for a relation, decayed by hop distance in the tree."""
    base = CREDIT.get(relation, 0.0)
    if relation in ("exact", "fuzzy"):
        return base
    return round(base * (DISTANCE_DECAY ** max(0, distance - 1)), 4)


@dataclass(frozen=True)
class Skill:
    id: str
    name: str
    category: str
    aliases: tuple[str, ...]
    parent: str | None


class Taxonomy:
    def __init__(self, path: Path | str = DATA_PATH):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        self.version: str = raw.get("version", "0")
        self.skills: dict[str, Skill] = {}
        self._alias_index: dict[str, str] = {}      # normalized surface -> skill id
        self._children: dict[str, list[str]] = {}
        self._by_category: dict[str, list[str]] = {}

        for sid, body in raw["skills"].items():
            skill = Skill(
                id=sid,
                name=body["name"],
                category=body.get("category", "other"),
                aliases=tuple(body.get("aliases", [])),
                parent=body.get("parent"),
            )
            self.skills[sid] = skill
            self._by_category.setdefault(skill.category, []).append(sid)
            if skill.parent:
                self._children.setdefault(skill.parent, []).append(sid)

            # Index the canonical name, the id, and every alias.
            for surface in (skill.name, sid.replace("_", " "), *skill.aliases):
                self._alias_index[_norm(surface)] = sid

        self._patterns = self._build_patterns()

    # ---------------------------------------------------------------- lookup

    def get(self, skill_id: str) -> Skill | None:
        return self.skills.get(skill_id)

    def display(self, skill_id: str) -> str:
        s = self.skills.get(skill_id)
        return s.name if s else skill_id.replace("_", " ").title()

    def resolve(self, surface: str) -> str | None:
        """Map a surface string to a canonical skill id, or None."""
        return self._alias_index.get(_norm(surface))

    def children_of(self, skill_id: str) -> list[str]:
        return self._children.get(skill_id, [])

    def ancestors_of(self, skill_id: str) -> list[str]:
        """Walk up the parent chain (cycle-safe)."""
        out, seen, cur = [], {skill_id}, self.skills.get(skill_id)
        while cur and cur.parent and cur.parent not in seen:
            out.append(cur.parent)
            seen.add(cur.parent)
            cur = self.skills.get(cur.parent)
        return out

    def descendants_of(self, skill_id: str) -> list[str]:
        """Walk down the child tree (cycle-safe, breadth-first)."""
        out, seen, queue = [], {skill_id}, list(self.children_of(skill_id))
        while queue:
            cur = queue.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            out.append(cur)
            queue.extend(self.children_of(cur))
        return out

    def siblings_of(self, skill_id: str) -> list[str]:
        skill = self.skills.get(skill_id)
        if not skill:
            return []
        return [s for s in self._by_category.get(skill.category, []) if s != skill_id]

    def relation(self, required: str, candidate: str) -> str | None:
        """
        How does `candidate` (from the resume) satisfy `required` (from the JD)?
        Returns: exact | child | parent | sibling | None
        """
        return self.relation_distance(required, candidate)[0]

    def relation_distance(self, required: str, candidate: str) -> tuple[str | None, int]:
        """
        Same as relation(), but also returns hop distance in the skill tree.

        Distance matters: TensorFlow's direct parent is Deep Learning, but
        Machine Learning is three hops up. Treating both as equally strong
        evidence lets a resume that only says "machine learning" outrank one
        that actually lists PyTorch. Callers decay credit by this distance.
        """
        if required == candidate:
            return "exact", 0

        ancestors = self.ancestors_of(required)
        if candidate in ancestors:
            return "parent", ancestors.index(candidate) + 1

        depth = self._descendant_depth(required)
        if candidate in depth:
            return "child", depth[candidate]

        req, cand = self.skills.get(required), self.skills.get(candidate)
        if req and cand and req.category == cand.category:
            # Siblings sharing a direct parent are closer than siblings that
            # merely share a category. PyTorch and TensorFlow both hang off
            # Deep Learning; LangChain is in the same category but a different
            # branch, so it must not outrank PyTorch as TensorFlow evidence.
            same_parent = req.parent is not None and req.parent == cand.parent
            return "sibling", 1 if same_parent else 2
        return None, 0

    def _descendant_depth(self, skill_id: str) -> dict[str, int]:
        """BFS depth of every descendant below skill_id."""
        depth: dict[str, int] = {}
        queue = [(child, 1) for child in self.children_of(skill_id)]
        while queue:
            cur, d = queue.pop(0)
            if cur in depth or cur == skill_id:
                continue
            depth[cur] = d
            queue.extend((c, d + 1) for c in self.children_of(cur))
        return depth

    # ------------------------------------------------------------ extraction

    def _build_patterns(self) -> list[tuple[re.Pattern[str], str]]:
        """
        Longest-surface-first regex list so 'machine learning' wins over 'learning',
        and 'react native' would win over 'react'. Word-boundary anchored, with
        special handling for symbol-bearing names like C++ and C#.
        """
        pairs = sorted(self._alias_index.items(), key=lambda kv: -len(kv[0]))
        out = []
        for surface, sid in pairs:
            esc = re.escape(surface)
            # Allow ' ', '-', '.', '_' to be interchangeable separators.
            esc = esc.replace(r"\ ", r"[\s\-\._]{0,2}")
            # Second lookbehind kills hyphen-compound false positives:
            # 'Five-node' must not match 'node', 'multi-cloud' must not match 'cloud'.
            left = r"(?<![A-Za-z0-9+#])(?<![A-Za-z0-9]-)"
            right = r"(?![A-Za-z0-9])" if surface[-1] in "+#" else r"(?![A-Za-z0-9+#])"
            out.append((re.compile(left + esc + right, re.IGNORECASE), sid))
        return out

    def extract_skills(self, text: str, mask_urls: bool = True) -> dict[str, str]:
        """
        Find every canonical skill mentioned in `text`.
        Returns {skill_id: surface_form_as_written}.

        Overlapping matches are suppressed: once a span is claimed by a longer
        surface, shorter surfaces inside it are ignored. This is what stops
        'Java' firing inside 'JavaScript'.

        URLs are masked first. Without it, every resume carrying a
        'github.com/username' profile link registers GitHub as a skill, and
        'python.org' would register Python -- measured at 56/56 false positives
        on the evaluation set before the mask was added.
        """
        if mask_urls:
            text = _URL_MASK.sub(lambda m: " " * len(m.group(0)), text)

        found: dict[str, str] = {}
        claimed: list[tuple[int, int]] = []

        for pattern, sid in self._patterns:
            for m in pattern.finditer(text):
                span = m.span()
                if any(span[0] < c_end and c_start < span[1] for c_start, c_end in claimed):
                    continue
                claimed.append(span)
                found.setdefault(sid, m.group(0).strip())
        return found

    def all_ids(self) -> list[str]:
        return list(self.skills.keys())


def _norm(s: str) -> str:
    """Normalize a surface string for dictionary lookup."""
    s = s.lower().strip()
    s = re.sub(r"[\-_\.]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s


@lru_cache(maxsize=1)
def get_taxonomy() -> Taxonomy:
    """Process-wide singleton. Loading is cheap but the regex build is not."""
    return Taxonomy()
