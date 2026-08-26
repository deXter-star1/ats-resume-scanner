"""
Evaluation harness. Measures the four things the assignment asks about:

  1. SKILL EXTRACTION   precision / recall / F1 against ground-truth skill sets
  2. MATCHING ACCURACY  are JD required skills classified correctly, and does
                        partial credit fire where it should
  3. SCORE CONSISTENCY  identical inputs must produce identical scores
  4. SCORE VALIDITY     do aligned pairs outscore mismatched ones, and does the
                        verdict band agree with the expected band
  5. RECOMMENDATION QUALITY  are recommendations present, specific, and grounded
                        in facts the report actually computed

Run:
    python tests/generate_cases.py
    python tests/evaluate.py

Writes samples/testcases/eval_report.json and prints a summary.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.embeddings import warmup                      # noqa: E402
from app.core.jd_parser import parse_jd                     # noqa: E402
from app.core.pipeline import analyze_text                  # noqa: E402
from app.core.resume_parser import parse_resume             # noqa: E402
from app.core.ingestion import normalize_text               # noqa: E402

CASES_PATH = ROOT / "samples" / "testcases" / "cases.json"
REPORT_PATH = ROOT / "samples" / "testcases" / "eval_report.json"

CONSISTENCY_RUNS = 3
BAND_RANGES = {"strong": (60.0, 100.0), "moderate": (35.0, 75.0), "poor": (0.0, 45.0)}


# ==========================================================================
# 1. Skill extraction
# ==========================================================================

def eval_skill_extraction(cases: list[dict]) -> dict:
    precisions, recalls, f1s = [], [], []
    missed: Counter[str] = Counter()
    spurious: Counter[str] = Counter()
    per_case: list[dict] = []

    for case in cases:
        expected = set(case["ground_truth"]["resume_skills"])
        resume = parse_resume(normalize_text(case["resume_text"]), "txt")
        found = set(resume.skills)

        tp = len(expected & found)
        fp = len(found - expected)
        fn = len(expected - found)

        precision = tp / (tp + fp) if (tp + fp) else 1.0
        recall = tp / (tp + fn) if (tp + fn) else 1.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        missed.update(expected - found)
        spurious.update(found - expected)

        per_case.append({
            "case_id": case["case_id"],
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "missed": sorted(expected - found),
            "spurious": sorted(found - expected),
        })

    return {
        "mean_precision": round(statistics.mean(precisions), 4),
        "mean_recall": round(statistics.mean(recalls), 4),
        "mean_f1": round(statistics.mean(f1s), 4),
        "perfect_cases": sum(1 for f in f1s if f == 1.0),
        "total_cases": len(cases),
        "most_missed": missed.most_common(8),
        "most_spurious": spurious.most_common(8),
        "worst_cases": sorted(per_case, key=lambda c: c["f1"])[:5],
    }


# ==========================================================================
# 2. JD parsing / matching accuracy
# ==========================================================================

def eval_matching(cases: list[dict]) -> dict:
    req_p, req_r = [], []
    partial_fired = 0
    adjacent_cases = 0
    classification = Counter()

    for case in cases:
        expected_req = set(case["ground_truth"]["jd_required_skills"])
        jd = parse_jd(case["jd_text"])
        found_req = {s.skill_id for s in jd.required_skills}

        tp = len(expected_req & found_req)
        fp = len(found_req - expected_req)
        fn = len(expected_req - found_req)
        req_p.append(tp / (tp + fp) if (tp + fp) else 1.0)
        req_r.append(tp / (tp + fn) if (tp + fn) else 1.0)

        result = analyze_text(case["resume_text"], case["jd_text"])
        report = result.report
        for match in (report.matched_skills + report.partially_matched_skills
                      + report.missing_skills):
            classification[match.match_type.value] += 1

        # Partial credit should be doing real work on adjacent-role cases:
        # transferable skills are exactly what it exists to detect.
        if case["case_id"].startswith("adjacent"):
            adjacent_cases += 1
            if report.partially_matched_skills:
                partial_fired += 1

    return {
        "jd_required_precision": round(statistics.mean(req_p), 4),
        "jd_required_recall": round(statistics.mean(req_r), 4),
        "match_type_distribution": dict(classification),
        "adjacent_cases": adjacent_cases,
        "adjacent_cases_with_partial_credit": partial_fired,
        "partial_credit_fire_rate": (
            round(partial_fired / adjacent_cases, 4) if adjacent_cases else 0.0
        ),
    }


# ==========================================================================
# 3. Score consistency
# ==========================================================================

def eval_consistency(cases: list[dict], runs: int = CONSISTENCY_RUNS) -> dict:
    unstable: list[dict] = []
    max_spread = 0.0

    for case in cases:
        scores = []
        for _ in range(runs):
            report = analyze_text(case["resume_text"], case["jd_text"]).report
            scores.append(report.overall_score)
        spread = max(scores) - min(scores)
        max_spread = max(max_spread, spread)
        if spread > 0:
            unstable.append({"case_id": case["case_id"], "scores": scores,
                             "spread": round(spread, 4)})

    return {
        "runs_per_case": runs,
        "cases_tested": len(cases),
        "unstable_cases": len(unstable),
        "max_spread": round(max_spread, 4),
        "deterministic": len(unstable) == 0,
        "examples": unstable[:5],
    }


# ==========================================================================
# 4. Score validity
# ==========================================================================

def eval_validity(cases: list[dict]) -> dict:
    by_band: dict[str, list[float]] = {"strong": [], "moderate": [], "poor": []}
    in_range = 0
    out_of_range: list[dict] = []
    rows: list[dict] = []

    for case in cases:
        report = analyze_text(case["resume_text"], case["jd_text"]).report
        band = case["expected_band"]
        score = report.overall_score
        by_band[band].append(score)

        lo, hi = BAND_RANGES[band]
        if lo <= score <= hi:
            in_range += 1
        else:
            out_of_range.append({
                "case_id": case["case_id"], "expected_band": band,
                "score": score, "expected_range": [lo, hi],
                "verdict": report.verdict,
            })

        rows.append({
            "case_id": case["case_id"],
            "expected_band": band,
            "overall_score": score,
            "verdict": report.verdict,
            "skills": report.skills_match_score,
            "semantic": report.semantic_similarity_score,
            "keywords": report.keyword_match_score,
            "experience": report.experience_match_score,
            "education": report.education_match_score,
        })

    means = {b: round(statistics.mean(v), 2) if v else 0.0 for b, v in by_band.items()}

    # Separation: the ordering strong > moderate > poor is the real test. If
    # that ordering breaks, the score is not measuring fit.
    ordering_holds = means["strong"] > means["moderate"] > means["poor"]

    return {
        "band_means": means,
        "band_counts": {b: len(v) for b, v in by_band.items()},
        "ordering_holds": ordering_holds,
        "strong_vs_poor_gap": round(means["strong"] - means["poor"], 2),
        "in_expected_range": in_range,
        "total_cases": len(cases),
        "band_accuracy": round(in_range / len(cases), 4),
        "out_of_range": out_of_range[:10],
        "rows": rows,
    }


# ==========================================================================
# 5. Recommendation quality
# ==========================================================================

def eval_recommendations(cases: list[dict]) -> dict:
    counts, grounded, specific, with_example = [], 0, 0, 0
    total_recs = 0
    categories = Counter()
    empty_cases: list[str] = []

    for case in cases:
        report = analyze_text(case["resume_text"], case["jd_text"]).report
        recs = report.recommendations
        counts.append(len(recs))
        if not recs:
            empty_cases.append(case["case_id"])

        missing_names = {m.display for m in report.missing_skills}
        partial_names = {m.display for m in report.partially_matched_skills}

        for rec in recs:
            total_recs += 1
            categories[rec.category] += 1
            if rec.example:
                with_example += 1
            # Specific = names something concrete, not generic advice.
            if any(ch.isdigit() for ch in rec.issue) or ":" in rec.issue:
                specific += 1
            # Grounded = a skill recommendation actually references a skill the
            # report flagged. Catches recommendations invented from nothing.
            if rec.category != "skills":
                grounded += 1
            elif any(name in rec.issue or name in (rec.example or "")
                     for name in (missing_names | partial_names)):
                grounded += 1

    return {
        "mean_recommendations_per_case": round(statistics.mean(counts), 2),
        "min_recommendations": min(counts),
        "max_recommendations": max(counts),
        "cases_with_no_recommendations": len(empty_cases),
        "total_recommendations": total_recs,
        "grounded_rate": round(grounded / total_recs, 4) if total_recs else 0.0,
        "specific_rate": round(specific / total_recs, 4) if total_recs else 0.0,
        "with_example_rate": round(with_example / total_recs, 4) if total_recs else 0.0,
        "category_distribution": dict(categories),
    }


# ==========================================================================
# Runner
# ==========================================================================

def eval_quality_separation(cases: list[dict]) -> dict:
    """
    Resume writing quality must be scored independently of role fit.

    The weak_resume cases exist specifically to test this: they list every
    required skill (so fit is genuinely strong) but are written badly. If the
    quality score does not separate them from well-written resumes, then either
    the quality analysis is not working or it has leaked into the fit score.
    """
    by_band: dict[str, list[float]] = {"high": [], "medium": [], "low": []}

    for case in cases:
        report = analyze_text(case["resume_text"], case["jd_text"]).report
        by_band.setdefault(case.get("expected_quality_band", "high"), []).append(
            report.quality.overall
        )

    means = {b: round(statistics.mean(v), 2) if v else None
             for b, v in by_band.items()}
    ordering = (means.get("high") or 0) > (means.get("low") or 0)

    return {
        "quality_means_by_expected_band": means,
        "counts": {b: len(v) for b, v in by_band.items()},
        "high_beats_low": ordering,
        "high_low_gap": (round((means.get("high") or 0) - (means.get("low") or 0), 2)),
    }


def main() -> int:
    if not CASES_PATH.exists():
        print(f"Missing {CASES_PATH}. Run: python tests/generate_cases.py")
        return 1

    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    print(f"Loaded {len(cases)} test cases.\n")

    warmup()
    started = time.perf_counter()

    print("1/6  skill extraction ...")
    extraction = eval_skill_extraction(cases)
    print("2/6  matching accuracy ...")
    matching = eval_matching(cases)
    print("3/6  score consistency ...")
    consistency = eval_consistency(cases)
    print("4/6  score validity ...")
    validity = eval_validity(cases)
    print("5/6  recommendation quality ...")
    recommendations = eval_recommendations(cases)
    print("6/6  quality separation ...")
    quality_sep = eval_quality_separation(cases)

    elapsed = round(time.perf_counter() - started, 2)

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "case_count": len(cases),
        "elapsed_seconds": elapsed,
        "skill_extraction": extraction,
        "matching": matching,
        "consistency": consistency,
        "validity": validity,
        "recommendations": recommendations,
        "quality_separation": quality_sep,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    _print_summary(report)
    print(f"\nFull report -> {REPORT_PATH.relative_to(ROOT)}")
    return 0


def _print_summary(r: dict) -> None:
    e, m, c, v, rec = (r["skill_extraction"], r["matching"], r["consistency"],
                       r["validity"], r["recommendations"])

    line = "=" * 64
    print(f"\n{line}\nEVALUATION SUMMARY  ({r['case_count']} cases, "
          f"{r['elapsed_seconds']}s)\n{line}")

    print("\n1. SKILL EXTRACTION")
    print(f"   precision {e['mean_precision']:.3f}   recall {e['mean_recall']:.3f}   "
          f"F1 {e['mean_f1']:.3f}")
    print(f"   perfect extractions: {e['perfect_cases']}/{e['total_cases']}")
    if e["most_missed"]:
        print(f"   most missed: {', '.join(f'{s}({n})' for s, n in e['most_missed'][:5])}")
    if e["most_spurious"]:
        print(f"   most spurious: {', '.join(f'{s}({n})' for s, n in e['most_spurious'][:5])}")

    print("\n2. MATCHING ACCURACY")
    print(f"   JD required-skill precision {m['jd_required_precision']:.3f}   "
          f"recall {m['jd_required_recall']:.3f}")
    print(f"   match types: {m['match_type_distribution']}")
    print(f"   partial credit fired on {m['adjacent_cases_with_partial_credit']}/"
          f"{m['adjacent_cases']} adjacent-role cases")

    print("\n3. SCORE CONSISTENCY")
    print(f"   {c['runs_per_case']} runs x {c['cases_tested']} cases")
    print(f"   unstable cases: {c['unstable_cases']}   max spread: {c['max_spread']}")
    print(f"   deterministic: {c['deterministic']}")

    print("\n4. SCORE VALIDITY")
    print(f"   mean by expected band: {v['band_means']}")
    print(f"   ordering strong > moderate > poor: {v['ordering_holds']}")
    print(f"   strong-vs-poor gap: {v['strong_vs_poor_gap']} points")
    print(f"   within expected range: {v['in_expected_range']}/{v['total_cases']} "
          f"({v['band_accuracy']:.1%})")

    print("\n5. RECOMMENDATION QUALITY")
    print(f"   mean per case {rec['mean_recommendations_per_case']} "
          f"(range {rec['min_recommendations']}-{rec['max_recommendations']})")
    print(f"   grounded {rec['grounded_rate']:.1%}   "
          f"specific {rec['specific_rate']:.1%}   "
          f"with example {rec['with_example_rate']:.1%}")
    print(f"   cases with none: {rec['cases_with_no_recommendations']}")

    q = r["quality_separation"]
    print("\n6. QUALITY SEPARATION (independent of fit)")
    print(f"   quality mean by expected writing band: "
          f"{q['quality_means_by_expected_band']}")
    print(f"   well-written beats badly-written: {q['high_beats_low']} "
          f"(gap {q['high_low_gap']} points)")


if __name__ == "__main__":
    raise SystemExit(main())
