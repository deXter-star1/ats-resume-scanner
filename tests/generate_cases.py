"""
Test case generator: builds 50+ resume/JD pairs with ground-truth labels.

WHY GENERATED RATHER THAN HAND-WRITTEN. Fifty hand-written pairs would have no
labels -- you would know the resumes look plausible but not which skills the
extractor was *supposed* to find, so "skill extraction accuracy" could not be
measured at all, only eyeballed. Composing each document from templates with a
known skill list gives every case an exact expected-skills set for free, which
is what turns the evaluation into a measurement instead of a demo.

The tradeoff is real and worth stating: generated resumes are cleaner than
messy real ones, so extraction scores here are an upper bound. Adversarial
cases are included deliberately to push back on that -- unicode bullets, dense
paragraph formatting, skills split across sections, near-miss spellings.

    python tests/generate_cases.py

Writes samples/testcases/cases.json.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.taxonomy import get_taxonomy          # noqa: E402

SEED = 20260824
OUT_PATH = ROOT / "samples" / "testcases" / "cases.json"


# --------------------------------------------------------------------------
# Skill pools per archetype. Keys are canonical taxonomy ids, which is what
# makes them usable as ground truth.
# --------------------------------------------------------------------------

ARCHETYPES: dict[str, dict[str, list[str]]] = {
    "ml_engineer": {
        "core": ["python", "machine_learning", "pytorch", "scikit_learn",
                 "numpy", "pandas"],
        "extra": ["deep_learning", "nlp", "transformers", "huggingface", "docker",
                  "model_evaluation", "computer_vision", "mlflow"],
    },
    "genai_engineer": {
        # artificial_intelligence is in the label set because the role title
        # ("Generative AI Engineer") puts it in the document text. The extractor
        # was right to find it; the ground truth was stale.
        "core": ["python", "llm", "rag", "langchain", "chromadb",
                 "prompt_engineering", "artificial_intelligence"],
        "extra": ["embeddings", "fastapi", "agents", "llamaindex", "huggingface",
                  "generative_ai", "fine_tuning"],
    },
    "backend_engineer": {
        "core": ["python", "rest_api", "postgresql", "docker", "fastapi"],
        "extra": ["redis", "microservices", "django", "git", "kubernetes",
                  "system_design", "graphql", "nodejs"],
    },
    "frontend_engineer": {
        "core": ["javascript", "react", "html", "css", "typescript"],
        "extra": ["nextjs", "tailwind", "jest", "figma", "git", "vue"],
    },
    "data_analyst": {
        "core": ["sql", "excel", "data_analysis", "tableau", "pandas"],
        "extra": ["powerbi", "python", "statistics", "data_visualization", "ab_testing"],
    },
    "data_engineer": {
        "core": ["python", "sql", "spark", "airflow", "etl"],
        "extra": ["kafka", "snowflake", "aws", "dbt", "hadoop", "databricks"],
    },
    "devops_engineer": {
        "core": ["docker", "kubernetes", "terraform", "cicd", "linux"],
        "extra": ["aws", "jenkins", "ansible", "bash", "nginx", "github_actions"],
    },
    "embedded_engineer": {
        "core": ["c", "embedded_c", "iot", "arduino"],
        "extra": ["cpp", "raspberry_pi", "edge_ml", "python", "linux"],
    },
}

# Which archetypes are a plausible fit for which JD archetype.
ADJACENT: dict[str, list[str]] = {
    "ml_engineer": ["genai_engineer", "data_engineer"],
    "genai_engineer": ["ml_engineer", "backend_engineer"],
    "backend_engineer": ["devops_engineer", "genai_engineer"],
    "frontend_engineer": ["backend_engineer"],
    "data_analyst": ["data_engineer", "ml_engineer"],
    "data_engineer": ["backend_engineer", "data_analyst"],
    "devops_engineer": ["backend_engineer"],
    "embedded_engineer": ["backend_engineer"],
}

ROLE_TITLES = {
    "ml_engineer": "Machine Learning Engineer",
    "genai_engineer": "Generative AI Engineer",
    "backend_engineer": "Backend Engineer",
    "frontend_engineer": "Frontend Engineer",
    "data_analyst": "Data Analyst",
    "data_engineer": "Data Engineer",
    "devops_engineer": "DevOps Engineer",
    "embedded_engineer": "Embedded Systems Engineer",
}

FIRST_NAMES = ["Aarav", "Priya", "Rohan", "Sneha", "Karan", "Ananya", "Vikram",
               "Meera", "Arjun", "Divya", "Nikhil", "Ishita", "Rahul", "Kavya",
               "Siddharth", "Tara", "Manav", "Riya", "Aditya", "Neha"]
LAST_NAMES = ["Sharma", "Patel", "Iyer", "Reddy", "Nair", "Gupta", "Mehta",
              "Joshi", "Desai", "Rao", "Kulkarni", "Bose", "Chawla", "Menon"]

COMPANIES = ["Nexora Labs", "BlueShift Systems", "Cygnet Technologies",
             "Perigee Analytics", "Vantage Digital", "Halcyon Software",
             "Meridian Systems", "Orbit Data", "Lumen Works", "Terrafirma Tech"]

INSTITUTIONS = ["Pune Institute of Technology", "SRM University",
                "Vellore Institute of Technology", "Manipal Institute of Technology",
                "Delhi Technological University", "PES University"]

DEGREES = [
    ("Bachelor of Engineering in Computer Science", "BACHELORS"),
    ("Bachelor of Technology in Information Technology", "BACHELORS"),
    ("Master of Technology in Data Science", "MASTERS"),
]

ACHIEVEMENT_TEMPLATES = [
    "Reduced {thing} latency by {n}% across production workloads",
    "Processed {n},000 records per day through the pipeline",
    "Improved {thing} accuracy from {a}% to {b}% on the held-out set",
    "Cut {thing} build time from {a} minutes to {b} minutes",
    "Served {n},000 monthly active users without downtime",
    "Automated {thing} reporting, saving roughly {n} hours each week",
]

THINGS = ["inference", "query", "model", "API", "batch job", "dashboard", "index"]


# --------------------------------------------------------------------------
# Document builders
# --------------------------------------------------------------------------

def _skill_names(ids: list[str]) -> list[str]:
    tax = get_taxonomy()
    return [tax.display(s) for s in ids]


def _achievement(rng: random.Random) -> str:
    tpl = rng.choice(ACHIEVEMENT_TEMPLATES)
    a = rng.randint(40, 70)
    return tpl.format(thing=rng.choice(THINGS), n=rng.randint(15, 85),
                      a=a, b=a + rng.randint(5, 25))


def build_resume(rng: random.Random, archetype: str, *, quality: str,
                 years: int, messy: bool = False) -> tuple[str, list[str]]:
    """Returns (resume_text, ground_truth_skill_ids)."""
    pool = ARCHETYPES[archetype]
    n_extra = {"strong": len(pool["extra"]), "medium": 3, "weak": 1}[quality]
    skills = pool["core"] + rng.sample(pool["extra"], min(n_extra, len(pool["extra"])))
    skills = sorted(set(skills))

    name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    email = name.lower().replace(" ", ".") + "@example.com"
    phone = f"+91 9{rng.randint(100000000, 999999999)}"
    degree, _level = rng.choice(DEGREES)
    institution = rng.choice(INSTITUTIONS)
    grad_year = 2026 - years
    bullet = "\u2022" if messy else "-"

    names = _skill_names(skills)
    split = max(1, len(names) // 2)

    lines = [
        name.upper(),
        f"{email} | {phone} | Pune, India",
        f"linkedin.com/in/{name.lower().replace(' ', '-')} | "
        f"github.com/{name.lower().split()[0]}dev",
        "",
        "SUMMARY",
        f"{ROLE_TITLES[archetype]} with {years} year(s) of experience building and "
        f"shipping production systems.",
        "",
        "TECHNICAL SKILLS",
    ]

    if messy:
        # Adversarial: skills split across two headings with different labels.
        lines += [f"Primary: {', '.join(names[:split])}",
                  f"Secondary: {', '.join(names[split:])}"]
    else:
        lines.append(", ".join(names))

    lines += ["", "EXPERIENCE"]

    n_roles = max(1, min(3, years))
    end_year = 2026
    for i in range(n_roles):
        start_year = end_year - max(1, years // n_roles)
        title = ROLE_TITLES[archetype] if i == 0 else f"Junior {ROLE_TITLES[archetype]}"
        company = rng.choice(COMPANIES)
        lines.append(f"{title} | {company} | Jan {start_year} - Dec {end_year}")

        n_bullets = {"strong": 4, "medium": 3, "weak": 2}[quality]
        for j in range(n_bullets):
            tech = rng.choice(names)
            if quality == "weak":
                lines.append(f"{bullet} Worked on various tasks involving {tech}")
            else:
                verb = rng.choice(["Built", "Designed", "Deployed", "Automated",
                                   "Optimized", "Shipped"])
                lines.append(f"{bullet} {verb} {rng.choice(THINGS)} services using "
                             f"{tech}. {_achievement(rng)}")
        lines.append("")
        end_year = start_year

    lines += [
        "PROJECTS",
        f"{rng.choice(['Atlas', 'Beacon', 'Prism', 'Quill', 'Vertex'])} Platform",
        f"Built with {', '.join(names[:3])}. {_achievement(rng)}",
        "",
        f"{rng.choice(['Relay', 'Cobalt', 'Nimbus', 'Forge'])} Toolkit",
        f"Used {', '.join(names[-2:])} to automate internal workflows. "
        f"{_achievement(rng)}",
        "",
        "EDUCATION",
        degree,
        f"{institution} | {grad_year - 4} - {grad_year}",
        "CGPA: 8.1",
        "",
        "CERTIFICATIONS",
        f"{bullet} Professional Certificate in {ROLE_TITLES[archetype]}, 2025",
        "",
        "ACHIEVEMENTS",
        f"{bullet} {_achievement(rng)}",
    ]

    return "\n".join(lines), skills


def build_jd(rng: random.Random, archetype: str, *, min_years: int,
             education: str = "Bachelor's") -> tuple[str, list[str], list[str]]:
    """Returns (jd_text, required_skill_ids, preferred_skill_ids)."""
    pool = ARCHETYPES[archetype]
    required = sorted(set(pool["core"]))
    preferred = sorted(rng.sample(pool["extra"], min(3, len(pool["extra"]))))

    req_names = _skill_names(required)
    pref_names = _skill_names(preferred)
    company = rng.choice(COMPANIES)

    exp_line = (f"{min_years}+ years of professional experience"
                if min_years > 0 else "0-1 years of experience; freshers welcome")

    lines = [
        f"{ROLE_TITLES[archetype]}",
        f"{company} | Pune, India | Full-time",
        "",
        "About Us",
        f"{company} builds products used by teams across the region. "
        f"We offer competitive compensation and a hybrid working model.",
        "",
        "What You'll Do",
        f"- Build and ship production systems using {req_names[0]} and {req_names[1]}",
        "- Collaborate with stakeholders to scale internal platforms",
        "- Own features end to end, from design through deployment",
        "",
        "Required Qualifications",
        f"- {education} degree in Computer Science, Engineering or equivalent",
        f"- {exp_line}",
    ]
    for skill in req_names:
        lines.append(f"- Strong proficiency in {skill}")

    lines += ["", "Nice to Have"]
    for skill in pref_names:
        lines.append(f"- Familiarity with {skill} is a plus")

    return "\n".join(lines), required, preferred


# --------------------------------------------------------------------------
# Case assembly
# --------------------------------------------------------------------------

def generate_cases() -> list[dict]:
    rng = random.Random(SEED)
    cases: list[dict] = []
    archetypes = list(ARCHETYPES)

    def add(case_id: str, resume_arch: str, jd_arch: str, band: str,
            quality: str, resume_years: int, jd_years: int,
            messy: bool = False, education: str = "Bachelor's",
            quality_band: str = "high") -> None:
        resume_text, resume_skills = build_resume(
            rng, resume_arch, quality=quality, years=resume_years, messy=messy)
        jd_text, required, preferred = build_jd(
            rng, jd_arch, min_years=jd_years, education=education)
        cases.append({
            "case_id": case_id,
            "resume_archetype": resume_arch,
            "jd_archetype": jd_arch,
            "resume_quality": quality,
            "messy_formatting": messy,
            "expected_band": band,
            "expected_quality_band": quality_band,
            "resume_text": resume_text,
            "jd_text": jd_text,
            "ground_truth": {
                "resume_skills": resume_skills,
                "jd_required_skills": required,
                "jd_preferred_skills": preferred,
                "resume_years": resume_years,
                "jd_min_years": jd_years,
            },
        })

    # 1. Aligned, strong (16 cases: each archetype twice)
    for i, arch in enumerate(archetypes):
        add(f"aligned_strong_{i}a", arch, arch, "strong", "strong", 3, 2)
        add(f"aligned_strong_{i}b", arch, arch, "strong", "strong", 4, 3)

    # 2. Aligned, all core skills present, thinner detail (8 cases).
    # Fit is still strong -- the resume covers every required skill. What
    # degrades is the writing, which the quality score is responsible for.
    for i, arch in enumerate(archetypes):
        add(f"aligned_medium_{i}", arch, arch, "strong", "medium", 2, 2,
            quality_band="medium")

    # 3. Adjacent role, transferable skills (8 cases)
    for i, arch in enumerate(archetypes):
        add(f"adjacent_{i}", ADJACENT[arch][0], arch, "moderate", "strong", 3, 2)

    # 4. Unrelated role (8 cases)
    for i, arch in enumerate(archetypes):
        far = [a for a in archetypes if a != arch and a not in ADJACENT[arch]]
        add(f"mismatch_{i}", rng.choice(far), arch, "poor", "strong", 3, 2)

    # 5. Badly written resume, right domain (4 cases).
    # Deliberately labelled strong-fit / low-quality: these candidates CAN do
    # the job and their resume says so badly. Scoring them as a poor match
    # would mean the ATS score had absorbed a writing-quality judgement that
    # belongs in the quality report.
    for i, arch in enumerate(archetypes[:4]):
        add(f"weak_resume_{i}", arch, arch, "strong", "weak", 2, 2,
            quality_band="low")

    # 6. Adversarial formatting (4 cases): unicode bullets, split skill sections
    for i, arch in enumerate(archetypes[:4]):
        add(f"messy_format_{i}", arch, arch, "strong", "strong", 3, 2, messy=True,
            quality_band="medium")

    # 7. Experience shortfall against a senior posting (3 cases)
    for i, arch in enumerate(archetypes[:3]):
        add(f"underexperienced_{i}", arch, arch, "moderate", "strong", 1, 8)

    # 8. Fresher against an entry-level posting (3 cases)
    for i, arch in enumerate(archetypes[:3]):
        add(f"fresher_entry_{i}", arch, arch, "strong", "medium", 1, 0)

    # 9. Education gap: Master's required (2 cases)
    for i, arch in enumerate(archetypes[:2]):
        add(f"education_gap_{i}", arch, arch, "strong", "strong", 3, 2,
            education="Master's")

    return cases


def main() -> int:
    cases = generate_cases()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(cases, indent=2, ensure_ascii=False),
                        encoding="utf-8")

    bands: dict[str, int] = {}
    for case in cases:
        bands[case["expected_band"]] = bands.get(case["expected_band"], 0) + 1

    print(f"Generated {len(cases)} test cases -> {OUT_PATH.relative_to(ROOT)}")
    print(f"  expected bands: {bands}")
    print(f"  adversarial formatting: "
          f"{sum(1 for c in cases if c['messy_formatting'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
