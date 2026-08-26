"""
Semantic matching layer.

Two decisions worth defending:

1. PLUGGABLE BACKEND. sentence-transformers (MiniLM) if installed, otherwise
   TF-IDF + TruncatedSVD (latent semantic analysis) from scikit-learn. Both
   produce dense vectors and both are deterministic. The fallback means the
   system never hard-fails on a missing 2GB torch download.

2. CHUNK-LEVEL MAX-POOLING, not whole-document cosine. Encoding an entire
   resume and an entire JD into one vector each and taking the cosine gives
   ~0.7 for almost any tech resume against any tech JD -- the shared domain
   vocabulary swamps the actual fit signal, so the number is useless as a
   score. Instead each JD requirement is matched against its best-covering
   resume chunk, and those per-requirement maxima are averaged. That produces
   spread AND explains itself: every requirement can point at the resume line
   that covered it.

Raw cosine ranges differ per backend, so each backend carries calibration
anchors mapping its native range onto 0-100.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

RANDOM_SEED = 42


@dataclass
class RequirementCoverage:
    requirement: str
    best_resume_chunk: str
    similarity: float                     # raw cosine, 0-1
    covered: bool                         # above the backend's "covered" anchor


@dataclass
class SemanticResult:
    score: float = 0.0                    # calibrated 0-100
    raw_mean_similarity: float = 0.0
    backend: str = "none"
    coverage: list[RequirementCoverage] = field(default_factory=list)
    strong_matches: list[str] = field(default_factory=list)
    weak_matches: list[str] = field(default_factory=list)
    note: str = ""


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------

class _MiniLMBackend:
    """sentence-transformers/all-MiniLM-L6-v2."""
    name = "sentence-transformers/all-MiniLM-L6-v2"
    # Anchors: below LO is unrelated, above HI is a strong semantic match.
    LO, HI = 0.12, 0.68
    COVERED = 0.42

    def __init__(self, model):
        self._model = model

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)


class _TfidfSvdBackend:
    """
    TF-IDF over word 1-2 grams, combined with taxonomy-driven chunk expansion.

    SVD IS DEFAULT-OFF, AND THAT IS A MEASURED DECISION. Latent Semantic
    Analysis is the textbook move here, but it was tested and rejected:

        backend            matching JD   mismatched JD (accounting)
        raw TF-IDF            0.166          0.000     <- separates cleanly
        TF-IDF + SVD          0.572          0.615     <- INVERTED

    On a corpus this small (a few dozen chunks) SVD collapses everything into a
    low-rank space where unrelated documents look similar, and the cosine stops
    being comparable across resume/JD pairs. Taxonomy expansion already supplies
    the semantic bridge that LSA was supposed to provide, so SVD adds distortion
    without adding recall. Set use_svd=True to reproduce the failure.
    """
    name = "tfidf + taxonomy expansion"
    # Anchors for raw TF-IDF cosine, which runs lower than neural cosine.
    LO, HI = 0.02, 0.30
    COVERED = 0.12

    def __init__(self, use_svd: bool = False):
        self.use_svd = use_svd
        if use_svd:
            self.name = "tfidf + svd (not recommended)"

    def encode(self, texts: list[str]) -> np.ndarray:
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, min_df=1,
            stop_words="english", lowercase=True, strip_accents="unicode",
        )
        try:
            matrix = vectorizer.fit_transform(texts)
        except ValueError:                 # empty vocabulary
            return np.zeros((len(texts), 1), dtype=np.float32)

        if self.use_svd:
            from sklearn.decomposition import TruncatedSVD
            n_components = min(64, matrix.shape[1] - 1, max(2, matrix.shape[0] // 2))
            if n_components >= 2 and matrix.shape[0] > 3:
                dense = TruncatedSVD(
                    n_components=n_components, random_state=RANDOM_SEED
                ).fit_transform(matrix)
            else:
                dense = matrix.toarray()
        else:
            dense = matrix.toarray()

        dense = np.asarray(dense, dtype=np.float32)
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return dense / norms


_BACKEND_CACHE: list = []


def get_backend(prefer_transformer: bool = True):
    """Resolve the embedding backend once per process."""
    if _BACKEND_CACHE:
        return _BACKEND_CACHE[0]

    backend = None
    if prefer_transformer:
        try:
            from sentence_transformers import SentenceTransformer
            backend = _MiniLMBackend(
                SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            )
        except Exception:                                       # noqa: BLE001
            backend = None

    if backend is None:
        backend = _TfidfSvdBackend()

    _BACKEND_CACHE.append(backend)
    return backend


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------

MIN_CHUNK_WORDS = 4
MAX_CHUNK_WORDS = 80

# Requirement lines that other score components already own. Leaving them in
# the semantic pool would double-count them AND drag the mean down, since no
# resume bullet is ever going to look like "0-1 years of experience".
_NON_SEMANTIC_REQ = re.compile(
    r"^\s*[\-\*\u2022]?\s*("
    r"(?:\d+\s*[\-\u2013to]+\s*)?\d*\s*\+?\s*(?:years?|yrs?|months?)\b[^.]{0,40}$"
    r"|bachelor|master|b\.?tech|b\.?e\b|m\.?tech|phd|degree in\b"
    r"|freshers? welcome|entry[\s-]level only"
    r"|equal opportunity|we offer|benefits include|apply (?:now|via|at)"
    r")", re.I,
)


def _is_scorable_requirement(text: str) -> bool:
    if _NON_SEMANTIC_REQ.match(text.strip()):
        return False
    return len(text.split()) >= MIN_CHUNK_WORDS


def expand_chunk(text: str) -> str:
    """
    Append canonical skill names and their ancestors to a chunk before
    vectorizing.

    This is document expansion: the lexical backend has no idea that "PyTorch"
    and "machine learning fundamentals" are related, but the taxonomy does. By
    injecting 'PyTorch Deep Learning Machine Learning' into the chunk, that
    relationship becomes visible to TF-IDF. It is what lets the fallback backend
    do genuinely semantic matching instead of keyword overlap.

    Applied to both sides, so it cannot bias toward resume or JD.
    """
    from .taxonomy import get_taxonomy

    tax = get_taxonomy()
    found = tax.extract_skills(text)
    if not found:
        return text

    expansion: list[str] = []
    for sid in found:
        expansion.append(tax.display(sid))
        for ancestor in tax.ancestors_of(sid):
            expansion.append(tax.display(ancestor))

    # dict.fromkeys preserves order and dedupes, keeping the output stable.
    return text + " " + " ".join(dict.fromkeys(expansion))


def chunk_text(text: str) -> list[str]:
    """
    Split into semantic units: bullets stay whole, prose splits on sentences,
    over-long units get windowed. Fragments shorter than MIN_CHUNK_WORDS are
    dropped -- 'Skills:' as a standalone chunk is noise that drags similarity.
    """
    chunks: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if re.match(r"^[\-\*\u2022]", line):
            units = [re.sub(r"^[\-\*\u2022]\s*", "", line)]
        else:
            units = [p.strip() for p in re.split(r"(?<=[.;!?])\s+", line) if p.strip()]

        for unit in units:
            words = unit.split()
            if len(words) < MIN_CHUNK_WORDS:
                continue
            if len(words) <= MAX_CHUNK_WORDS:
                chunks.append(unit)
            else:
                for i in range(0, len(words), MAX_CHUNK_WORDS):
                    window = " ".join(words[i : i + MAX_CHUNK_WORDS])
                    if len(window.split()) >= MIN_CHUNK_WORDS:
                        chunks.append(window)
    return chunks


def jd_requirement_chunks(jd) -> list[str]:
    """
    Requirement-bearing chunks only. Company boilerplate ('we offer equity',
    'we are an equal opportunity employer') is excluded -- matching it would
    reward a resume for containing HR language.
    """
    parts: list[str] = []
    for key in ("required", "responsibilities", "preferred"):
        if body := jd.sections.get(key):
            parts.append(body)

    if not parts:
        parts = [jd.sections.get("_full") or jd.raw_text]

    return [c for c in chunk_text("\n".join(parts)) if _is_scorable_requirement(c)]


def resume_evidence_chunks(resume) -> list[str]:
    """Chunks from the parts of a resume that carry evidence of capability."""
    parts: list[str] = []
    for key in ("experience", "projects", "skills", "summary", "achievements",
                "certifications"):
        if body := resume.sections.get(key):
            parts.append(body)

    if not parts:
        parts = [resume.raw_text]

    return chunk_text("\n".join(parts))


# --------------------------------------------------------------------------
# Similarity
# --------------------------------------------------------------------------

def warmup() -> dict[str, float]:
    """
    Force the expensive lazy imports to happen now rather than inside the first
    user request.

    scikit-learn's feature_extraction module pulls in scipy, which costs several
    seconds to import. Because that import sits inside encode(), merely
    constructing the backend does not pay it -- measured cold, the first scoring
    request took 12.3s while every subsequent one took ~50ms. Running one throwaway
    encode at startup moves that cost off the request path.
    """
    import time

    timings: dict[str, float] = {}

    start = time.perf_counter()
    backend = get_backend()
    backend.encode(["warmup document one about python", "warmup document two"])
    timings["embedding_backend"] = round(time.perf_counter() - start, 3)

    start = time.perf_counter()
    try:
        import textstat
        textstat.flesch_kincaid_grade("Warm up the readability model.")
    except Exception:                                          # noqa: BLE001
        pass
    timings["readability"] = round(time.perf_counter() - start, 3)

    return timings


def semantic_match(resume, jd, prefer_transformer: bool = True) -> SemanticResult:
    backend = get_backend(prefer_transformer)

    jd_chunks = jd_requirement_chunks(jd)
    resume_chunks = resume_evidence_chunks(resume)

    if not jd_chunks or not resume_chunks:
        return SemanticResult(
            score=0.0, backend=backend.name,
            note="Not enough text on one side to compute semantic similarity.",
        )

    # Expansion happens here so both sides get identical treatment.
    all_chunks = jd_chunks + resume_chunks
    vectors = backend.encode([expand_chunk(c) for c in all_chunks])

    jd_vecs = vectors[: len(jd_chunks)]
    resume_vecs = vectors[len(jd_chunks) :]

    sim_matrix = jd_vecs @ resume_vecs.T            # both sides L2-normalized
    best_idx = sim_matrix.argmax(axis=1)
    best_sim = sim_matrix.max(axis=1)

    coverage: list[RequirementCoverage] = []
    for i, requirement in enumerate(jd_chunks):
        sim = float(best_sim[i])
        coverage.append(RequirementCoverage(
            requirement=requirement[:220],
            best_resume_chunk=resume_chunks[int(best_idx[i])][:220],
            similarity=round(sim, 4),
            covered=sim >= backend.COVERED,
        ))

    raw_mean = float(np.mean(best_sim))
    score = _calibrate(raw_mean, backend.LO, backend.HI)

    ranked = sorted(coverage, key=lambda c: -c.similarity)
    return SemanticResult(
        score=score,
        raw_mean_similarity=round(raw_mean, 4),
        backend=backend.name,
        coverage=coverage,
        strong_matches=[c.requirement for c in ranked[:3] if c.covered],
        weak_matches=[c.requirement for c in ranked[-3:] if not c.covered],
        note=(f"{sum(c.covered for c in coverage)}/{len(coverage)} job requirements "
              f"have supporting evidence in the resume."),
    )


def _calibrate(raw: float, lo: float, hi: float) -> float:
    """
    Map a backend's native cosine range onto 0-100.

    Necessary because raw cosine is not comparable across backends: a 0.30 mean
    is mediocre for MiniLM and good for TF-IDF-SVD. Without this, swapping
    backends would silently shift every score.
    """
    if hi <= lo:
        return 0.0
    return round(max(0.0, min(1.0, (raw - lo) / (hi - lo))) * 100.0, 2)
