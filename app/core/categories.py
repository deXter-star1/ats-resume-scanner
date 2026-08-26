"""
Job category recommendation.

Scores the resume against a set of role profiles, each defined as weighted
signal skills. Partial credit flows through the taxonomy, so a resume listing
Django earns credit toward the Backend profile's 'python' signal without
needing the literal token.

Confidence is relative, not absolute: raw profile scores are normalized against
the strongest profile so the output reads as a ranking ("you look most like a
Backend Engineer") rather than a false probability.
"""
from __future__ import annotations

from .models import JobCategoryScore, ParsedResume
from .taxonomy import credit_for, get_taxonomy

# Signal weights: 3 = defining, 2 = strong, 1 = supporting.
CATEGORY_PROFILES: dict[str, dict[str, int]] = {
    "AI/ML Engineer": {
        "machine_learning": 3, "deep_learning": 3, "pytorch": 2, "tensorflow": 2,
        "scikit_learn": 2, "python": 2, "nlp": 2, "computer_vision": 2,
        "transformers": 2, "huggingface": 1, "model_evaluation": 1,
        "feature_engineering": 1, "numpy": 1, "pandas": 1, "docker": 1,
    },
    "Generative AI / LLM Engineer": {
        "llm": 3, "generative_ai": 3, "rag": 3, "langchain": 2, "prompt_engineering": 2,
        "embeddings": 2, "chromadb": 2, "agents": 2, "llamaindex": 2, "fine_tuning": 2,
        "python": 2, "faiss": 1, "fastapi": 1, "huggingface": 1, "pinecone": 1,
    },
    "Data Scientist": {
        "statistics": 3, "machine_learning": 3, "python": 2, "pandas": 2, "r": 2,
        "data_analysis": 2, "sql": 2, "model_evaluation": 2, "ab_testing": 2,
        "data_visualization": 1, "numpy": 1, "time_series": 1, "probability": 1,
    },
    "Data Analyst": {
        "sql": 3, "excel": 3, "data_analysis": 3, "data_visualization": 2,
        "tableau": 2, "powerbi": 2, "pandas": 2, "python": 1, "statistics": 1,
        "looker": 1,
    },
    "Data Engineer": {
        "etl": 3, "spark": 3, "airflow": 2, "kafka": 2, "sql": 2, "python": 2,
        "hadoop": 2, "snowflake": 2, "databricks": 2, "dbt": 1, "aws": 1,
        "postgresql": 1,
    },
    "MLOps Engineer": {
        "mlflow": 3, "kubernetes": 3, "docker": 3, "cicd": 2, "machine_learning": 2,
        "terraform": 2, "aws": 2, "kubeflow": 2, "airflow": 1, "dvc": 1,
        "weights_biases": 1, "python": 1,
    },
    "Backend Engineer": {
        "rest_api": 3, "sql": 2, "python": 2, "java": 2, "nodejs": 2, "django": 2,
        "fastapi": 2, "spring": 2, "microservices": 2, "postgresql": 2, "docker": 1,
        "redis": 1, "graphql": 1, "system_design": 1,
    },
    "Frontend Engineer": {
        "react": 3, "javascript": 3, "html": 2, "css": 2, "typescript": 2,
        "angular": 2, "vue": 2, "nextjs": 2, "tailwind": 1, "figma": 1, "jest": 1,
    },
    "Full Stack Engineer": {
        "react": 3, "nodejs": 3, "javascript": 2, "rest_api": 2, "mongodb": 2,
        "postgresql": 2, "express": 2, "docker": 1, "typescript": 1, "html": 1,
        "css": 1, "python": 1,
    },
    "DevOps / SRE": {
        "kubernetes": 3, "docker": 3, "terraform": 3, "cicd": 2, "jenkins": 2,
        "aws": 2, "linux": 2, "ansible": 2, "nginx": 1, "bash": 1, "github_actions": 1,
    },
    "Embedded / IoT Engineer": {
        "embedded_c": 3, "iot": 3, "c": 2, "arduino": 2, "raspberry_pi": 2,
        "edge_ml": 2, "cpp": 2, "linux": 1, "python": 1,
    },
    "QA / Test Engineer": {
        "testing": 3, "selenium": 3, "pytest": 2, "tdd": 2, "jest": 2,
        "cicd": 1, "python": 1, "agile": 1,
    },
}

# Below this, the profile is not worth showing at all.
MIN_ABSOLUTE_COVERAGE = 0.12


def validate_profiles() -> list[str]:
    """
    Every signal must be a real skill id. A typo or a category name used as a
    signal ('vector_db') can never match anything, so it silently becomes a
    permanent phantom gap recommended to every candidate. Called on import.
    """
    tax = get_taxonomy()
    problems = [
        f"{category}: unknown signal '{signal}'"
        for category, signals in CATEGORY_PROFILES.items()
        for signal in signals
        if signal not in tax.skills
    ]
    return problems


_PROFILE_PROBLEMS = validate_profiles()
if _PROFILE_PROBLEMS:                                          # pragma: no cover
    import warnings as _warnings
    _warnings.warn(
        "Invalid category profile signals: " + "; ".join(_PROFILE_PROBLEMS),
        stacklevel=2,
    )


def recommend_categories(resume: ParsedResume, top_n: int = 4) -> list[JobCategoryScore]:
    tax = get_taxonomy()
    resume_skills = sorted(resume.skills)

    scored: list[tuple[str, float, float, list[str]]] = []

    for category, signals in CATEGORY_PROFILES.items():
        earned = 0.0
        possible = float(sum(signals.values()))
        hits: list[tuple[float, str]] = []

        for signal, weight in signals.items():
            best_credit, best_evidence = 0.0, None
            for candidate in resume_skills:
                relation, distance = tax.relation_distance(signal, candidate)
                if relation is None:
                    continue
                credit = credit_for(relation, distance)
                if credit > best_credit:
                    best_credit, best_evidence = credit, tax.display(candidate)

            if best_credit > 0:
                earned += best_credit * weight
                # Only surface strong evidence as a named signal.
                if best_credit >= 0.6 and best_evidence:
                    hits.append((best_credit * weight, best_evidence))

        coverage = earned / possible if possible else 0.0
        top_signals = [name for _, name in sorted(hits, key=lambda kv: -kv[0])[:5]]
        scored.append((category, coverage, earned, top_signals))

    scored.sort(key=lambda t: (-t[1], t[0]))
    best_coverage = scored[0][1] if scored else 0.0
    if best_coverage <= 0:
        return []

    results: list[JobCategoryScore] = []
    for category, coverage, _earned, signals in scored[:top_n]:
        if coverage < MIN_ABSOLUTE_COVERAGE:
            continue
        results.append(JobCategoryScore(
            category=category,
            confidence=round(coverage / best_coverage, 4),
            matched_signals=signals,
        ))

    return results


def category_gap(resume: ParsedResume, category: str, limit: int = 6) -> list[str]:
    """Which of this category's signal skills the resume has no evidence for."""
    signals = CATEGORY_PROFILES.get(category)
    if not signals:
        return []

    tax = get_taxonomy()
    resume_skills = sorted(resume.skills)
    gaps: list[tuple[int, str]] = []

    for signal, weight in signals.items():
        has_evidence = any(
            tax.relation_distance(signal, c)[0] is not None for c in resume_skills
        )
        if not has_evidence:
            gaps.append((weight, tax.display(signal)))

    gaps.sort(key=lambda kv: (-kv[0], kv[1]))
    return [name for _, name in gaps[:limit]]
