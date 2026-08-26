"""
API smoke test. Run locally after `pip install -r requirements.txt`:

    python tests/smoke_api.py

Uses FastAPI's TestClient, so it needs no running server and no free port.
Exits non-zero if anything fails, which makes it usable as a pre-submit gate.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Isolate the smoke test from any real history database.
os.environ["ATS_DB_PATH"] = str(Path(tempfile.gettempdir()) / "ats_smoke.db")

from fastapi.testclient import TestClient          # noqa: E402

from app.api.main import app                       # noqa: E402
from app.db import store                           # noqa: E402

RESUME = (ROOT / "samples" / "sample_resume.txt").read_text()
JD = (ROOT / "samples" / "sample_jd.txt").read_text()

PASS, FAIL = "PASS", "FAIL"
results: list[tuple[str, str, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    results.append((PASS if condition else FAIL, name, detail))
    print(f"  [{PASS if condition else FAIL}] {name}" + (f"  {detail}" if detail else ""))


def main() -> int:
    store.reset_db()
    client = TestClient(app)

    print("\n--- meta ---")
    r = client.get("/api/health")
    check("GET /api/health", r.status_code == 200, r.text[:90])
    if r.status_code == 200:
        body = r.json()
        check("health reports taxonomy", body["taxonomy_skills"] > 100,
              f"{body['taxonomy_skills']} skills")
        check("health reports backend", bool(body["semantic_backend"]),
              body["semantic_backend"])

    r = client.get("/api/taxonomy/skills")
    check("GET /api/taxonomy/skills", r.status_code == 200,
          f"{r.json().get('total', 0)} skills" if r.status_code == 200 else "")

    r = client.get("/")
    check("GET / serves the web UI", r.status_code == 200 and "<html" in r.text.lower(),
          f"{r.status_code}, {len(r.text)} bytes")

    print("\n--- parsing ---")
    r = client.post(
        "/api/resume/upload",
        files={"file": ("resume.txt", RESUME.encode(), "text/plain")},
    )
    check("POST /api/resume/upload", r.status_code == 200, r.text[:90])
    if r.status_code == 200:
        parsed = r.json()["parsed"]
        check("upload extracted skills", len(parsed["skills"]) >= 10,
              f"{len(parsed['skills'])} skills")
        check("upload extracted contact", bool(parsed["contact"]["email"]),
              parsed["contact"].get("email") or "")

    r = client.post("/api/jd/analyze", json={"jd_text": JD})
    check("POST /api/jd/analyze", r.status_code == 200, r.text[:90])
    if r.status_code == 200:
        jd = r.json()
        check("jd split required/preferred",
              len(jd["required_skills"]) > 0 and len(jd["preferred_skills"]) > 0,
              f"{len(jd['required_skills'])} req / {len(jd['preferred_skills'])} pref")

    print("\n--- rejection paths ---")
    r = client.post(
        "/api/resume/upload",
        files={"file": ("bad.exe", b"MZ\x90\x00", "application/octet-stream")},
    )
    check("rejects unsupported type (415)", r.status_code == 415, str(r.status_code))

    r = client.post("/api/resume/upload", files={"file": ("e.txt", b"", "text/plain")})
    check("rejects empty file (400)", r.status_code == 400, str(r.status_code))

    r = client.post("/api/jd/analyze", json={"jd_text": "too short"})
    check("rejects short JD (422)", r.status_code == 422, str(r.status_code))

    print("\n--- scoring ---")
    r = client.post(
        "/api/ats/score",
        files={"file": ("resume.txt", RESUME.encode(), "text/plain")},
        data={"jd_text": JD, "save": "true"},
    )
    check("POST /api/ats/score", r.status_code == 200, r.text[:120])
    analysis_id = None
    if r.status_code == 200:
        env = r.json()
        rep = env["report"]
        analysis_id = env["analysis_id"]
        check("score in range", 0 <= rep["overall_score"] <= 100,
              f"{rep['overall_score']}")
        for field in ("skills_match_score", "experience_match_score",
                      "education_match_score", "keyword_match_score",
                      "semantic_similarity_score"):
            check(f"report has {field}", field in rep, str(rep.get(field)))
        check("report has breakdown", len(rep["score_breakdown"]) == 5)
        check("report has recommendations", len(rep["recommendations"]) > 0,
              f"{len(rep['recommendations'])}")
        check("report has assessment", len(rep["overall_assessment"]) > 50)
        check("report has categories", len(rep["job_categories"]) > 0)
        check("report has quality", rep["quality"]["structure_score"] > 0)
        # quality.overall is a computed @property; asdict() drops it unless
        # to_dict() injects it. The web UI reads this key directly.
        check("quality.overall serialized", "overall" in rep["quality"],
              str(rep["quality"].get("overall")))

    # PDF path: build a real PDF in-memory if reportlab is available, so the
    # binary ingestion route is exercised rather than assumed to work.
    try:
        import io
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas

        buf = io.BytesIO()
        cv = canvas.Canvas(buf, pagesize=letter)
        y = 750
        for line in RESUME.split("\n"):
            if y < 50:
                cv.showPage()
                y = 750
            cv.setFont("Helvetica", 9)
            cv.drawString(54, y, line[:95])
            y -= 12
        cv.save()
        rp = client.post(
            "/api/ats/score",
            files={"file": ("resume.pdf", buf.getvalue(), "application/pdf")},
            data={"jd_text": JD, "save": "false"},
        )
        check("POST /api/ats/score with a real PDF", rp.status_code == 200,
              str(rp.json()["report"]["overall_score"]) if rp.status_code == 200 else rp.text[:80])
    except ImportError:
        print("  [SKIP] PDF path (reportlab not installed: pip install reportlab)")

    r2 = client.post("/api/ats/score-text",
                     json={"resume_text": RESUME, "jd_text": JD, "save": False})
    check("POST /api/ats/score-text", r2.status_code == 200, r2.text[:90])

    if r.status_code == 200 and r2.status_code == 200:
        a, b = r.json()["report"]["overall_score"], r2.json()["report"]["overall_score"]
        check("file and text paths agree", abs(a - b) < 0.01, f"{a} vs {b}")

    r = client.post("/api/skills/gap", json={"resume_text": RESUME, "jd_text": JD})
    check("POST /api/skills/gap", r.status_code == 200, r.text[:90])

    r = client.post("/api/recommendations",
                    json={"resume_text": RESUME, "jd_text": JD, "save": False})
    check("POST /api/recommendations", r.status_code == 200, r.text[:90])

    print("\n--- history ---")
    r = client.get("/api/history?limit=5")
    check("GET /api/history", r.status_code == 200,
          f"total={r.json()['total']}" if r.status_code == 200 else "")

    if analysis_id:
        r = client.get(f"/api/history/{analysis_id}")
        check("GET /api/history/{id}", r.status_code == 200)

        r = client.get("/api/stats")
        check("GET /api/stats", r.status_code == 200,
              f"n={r.json()['total_analyses']}" if r.status_code == 200 else "")

        r = client.delete(f"/api/history/{analysis_id}")
        check("DELETE /api/history/{id}", r.status_code == 200)

        r = client.get(f"/api/history/{analysis_id}")
        check("deleted analysis returns 404", r.status_code == 404, str(r.status_code))

    print("\n--- session isolation ---")
    # A second client is a second browser: it must not see the first one's scans.
    other = TestClient(app)
    ro = other.get("/api/history")
    check("new visitor sees an empty history", ro.status_code == 200
          and ro.json()["total"] == 0, f"total={ro.json().get('total')}")

    ro2 = other.post("/api/ats/score-text",
                     json={"resume_text": RESUME, "jd_text": JD, "save": True})
    other_id = ro2.json()["analysis_id"]
    rx = client.get(f"/api/history/{other_id}")
    check("cannot read another session's analysis", rx.status_code == 404,
          str(rx.status_code))

    r = client.get("/api/history/does-not-exist")
    check("unknown id returns 404", r.status_code == 404, str(r.status_code))

    print("\n--- determinism across API calls ---")
    scores = []
    for _ in range(3):
        rr = client.post("/api/ats/score-text",
                         json={"resume_text": RESUME, "jd_text": JD, "save": False})
        scores.append(rr.json()["report"]["overall_score"])
    check("identical scores across 3 calls", len(set(scores)) == 1, str(scores))

    failed = sum(1 for status, _, _ in results if status == FAIL)
    total = len(results)
    print("\n" + "=" * 60)
    print(f"{total - failed}/{total} checks passed")
    print("=" * 60)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
