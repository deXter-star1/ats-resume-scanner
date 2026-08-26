"""
Analysis history storage.

Uses stdlib sqlite3 rather than an ORM. For a schema this small an ORM adds a
dependency and a mapping layer without buying anything, and raw SQL here is
about eighty lines with no migration story to maintain.

Two tables:
  analyses      one row per scoring run, with the full report as JSON
  skill_matches one row per JD skill per analysis, normalized

The normalized table exists so aggregate questions ("which skills are most
often missing across all analyses?") are a GROUP BY instead of loading and
walking every stored JSON blob.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

DEFAULT_DB_PATH = Path(
    os.getenv("ATS_DB_PATH", Path(__file__).resolve().parents[2] / "data" / "ats_history.db")
)

_LOCAL = threading.local()

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id                  TEXT PRIMARY KEY,
    session_id          TEXT,
    created_at          TEXT NOT NULL,
    resume_filename     TEXT,
    candidate_name      TEXT,
    candidate_email     TEXT,
    jd_title            TEXT,
    overall_score       REAL NOT NULL,
    verdict             TEXT,
    skills_score        REAL,
    experience_score    REAL,
    education_score     REAL,
    keyword_score       REAL,
    semantic_score      REAL,
    quality_score       REAL,
    top_category        TEXT,
    semantic_backend    TEXT,
    report_json         TEXT NOT NULL,
    resume_json         TEXT,
    jd_json             TEXT
);

CREATE INDEX IF NOT EXISTS idx_analyses_created  ON analyses(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_analyses_score    ON analyses(overall_score DESC);
CREATE INDEX IF NOT EXISTS idx_analyses_email    ON analyses(candidate_email);
CREATE INDEX IF NOT EXISTS idx_analyses_session  ON analyses(session_id);

CREATE TABLE IF NOT EXISTS skill_matches (
    analysis_id   TEXT NOT NULL,
    skill_id      TEXT NOT NULL,
    display       TEXT NOT NULL,
    importance    TEXT NOT NULL,
    match_type    TEXT NOT NULL,
    credit        REAL NOT NULL,
    PRIMARY KEY (analysis_id, skill_id),
    FOREIGN KEY (analysis_id) REFERENCES analyses(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_skill_match_type ON skill_matches(match_type);
CREATE INDEX IF NOT EXISTS idx_skill_id         ON skill_matches(skill_id);
"""


# --------------------------------------------------------------------------
# Connection handling
# --------------------------------------------------------------------------

def _connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    """
    One connection per thread. FastAPI runs sync route handlers in a thread
    pool, and a sqlite3 connection is not safe to share across threads.
    """
    path = Path(db_path or DEFAULT_DB_PATH)
    key = f"conn::{path}"

    conn = getattr(_LOCAL, key, None)
    if conn is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        setattr(_LOCAL, key, conn)
    return conn


@contextmanager
def transaction(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    conn = _connect(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def init_db(db_path: Path | str | None = None) -> None:
    with transaction(db_path) as conn:
        conn.executescript(SCHEMA)


def reset_db(db_path: Path | str | None = None) -> None:
    """Drop and recreate. Used by the test suite, never by the API."""
    with transaction(db_path) as conn:
        conn.executescript(
            "DROP TABLE IF EXISTS skill_matches; DROP TABLE IF EXISTS analyses;"
        )
        conn.executescript(SCHEMA)


# --------------------------------------------------------------------------
# Writes
# --------------------------------------------------------------------------

def save_analysis(result, resume_filename: str | None = None,
                  db_path: Path | str | None = None,
                  session_id: str | None = None) -> str:
    """Persist an AnalysisResult. Returns the analysis id."""
    report = result.report
    resume = result.resume
    jd = result.jd

    analysis_id = report.analysis_id
    top_category = report.job_categories[0].category if report.job_categories else None

    with transaction(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO analyses (
                id, session_id, created_at, resume_filename, candidate_name,
                candidate_email, jd_title, overall_score, verdict, skills_score,
                experience_score, education_score, keyword_score, semantic_score,
                quality_score, top_category, semantic_backend, report_json,
                resume_json, jd_json
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                analysis_id,
                session_id,
                report.created_at,
                resume_filename,
                resume.contact.name,
                resume.contact.email,
                jd.title,
                report.overall_score,
                report.verdict,
                report.skills_match_score,
                report.experience_match_score,
                report.education_match_score,
                report.keyword_match_score,
                report.semantic_similarity_score,
                report.quality.overall,
                top_category,
                report.engine_meta.get("semantic_backend"),
                json.dumps(report.to_dict(), ensure_ascii=False),
                json.dumps(resume.to_dict(), ensure_ascii=False),
                json.dumps(jd.to_dict(), ensure_ascii=False),
            ),
        )

        rows = [
            (analysis_id, m.skill_id, m.display, m.importance.value,
             m.match_type.value, m.credit)
            for m in (report.matched_skills + report.partially_matched_skills
                      + report.missing_skills)
        ]
        conn.executemany(
            "INSERT OR REPLACE INTO skill_matches "
            "(analysis_id, skill_id, display, importance, match_type, credit) "
            "VALUES (?,?,?,?,?,?)",
            rows,
        )

    return analysis_id


def delete_analysis(analysis_id: str, db_path: Path | str | None = None,
                    session_id: str | None = None) -> bool:
    with transaction(db_path) as conn:
        if session_id:
            cur = conn.execute(
                "DELETE FROM analyses WHERE id = ? AND session_id = ?",
                (analysis_id, session_id),
            )
        else:
            cur = conn.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
        conn.execute("DELETE FROM skill_matches WHERE analysis_id = ?", (analysis_id,))
        return cur.rowcount > 0


# --------------------------------------------------------------------------
# Reads
# --------------------------------------------------------------------------

SUMMARY_COLUMNS = (
    "id, created_at, resume_filename, candidate_name, candidate_email, jd_title, "
    "overall_score, verdict, skills_score, experience_score, education_score, "
    "keyword_score, semantic_score, quality_score, top_category"
)


def get_analysis(analysis_id: str, db_path: Path | str | None = None,
                 session_id: str | None = None) -> dict[str, Any] | None:
    """
    Fetch one analysis. When session_id is supplied the lookup is scoped to it,
    so knowing another visitor's analysis id is not enough to read their report.
    """
    conn = _connect(db_path)
    if session_id:
        row = conn.execute(
            "SELECT report_json, resume_json, jd_json FROM analyses "
            "WHERE id = ? AND session_id = ?",
            (analysis_id, session_id),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT report_json, resume_json, jd_json FROM analyses WHERE id = ?",
            (analysis_id,),
        ).fetchone()
    if not row:
        return None
    return {
        "report": json.loads(row["report_json"]),
        "resume": json.loads(row["resume_json"]) if row["resume_json"] else None,
        "jd": json.loads(row["jd_json"]) if row["jd_json"] else None,
    }


def list_analyses(
    limit: int = 20,
    offset: int = 0,
    candidate_email: str | None = None,
    min_score: float | None = None,
    db_path: Path | str | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """
    Paginated history, scoped to a browser session.

    session_id scoping exists because this runs on a public URL. Without it
    every visitor sees every other visitor's scans -- candidate names, scores
    and job titles -- which is other people's resume data.
    """
    limit = max(1, min(limit, 100))
    offset = max(0, offset)

    where, params = [], []
    if session_id:
        where.append("session_id = ?")
        params.append(session_id)
    if candidate_email:
        where.append("candidate_email = ?")
        params.append(candidate_email)
    if min_score is not None:
        where.append("overall_score >= ?")
        params.append(min_score)

    clause = f" WHERE {' AND '.join(where)}" if where else ""
    conn = _connect(db_path)

    total = conn.execute(
        f"SELECT COUNT(*) AS n FROM analyses{clause}", params
    ).fetchone()["n"]

    rows = conn.execute(
        f"SELECT {SUMMARY_COLUMNS} FROM analyses{clause} "
        f"ORDER BY created_at DESC LIMIT ? OFFSET ?",
        (*params, limit, offset),
    ).fetchall()

    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "items": [dict(r) for r in rows],
    }


def aggregate_stats(db_path: Path | str | None = None) -> dict[str, Any]:
    """Cross-analysis aggregates. This is what the normalized table is for."""
    conn = _connect(db_path)

    totals = conn.execute(
        "SELECT COUNT(*) AS analyses, AVG(overall_score) AS avg_score, "
        "MIN(overall_score) AS min_score, MAX(overall_score) AS max_score "
        "FROM analyses"
    ).fetchone()

    most_missing = conn.execute(
        "SELECT display, COUNT(*) AS n FROM skill_matches "
        "WHERE match_type = 'missing' GROUP BY skill_id "
        "ORDER BY n DESC, display ASC LIMIT 10"
    ).fetchall()

    most_matched = conn.execute(
        "SELECT display, COUNT(*) AS n FROM skill_matches "
        "WHERE match_type = 'exact' GROUP BY skill_id "
        "ORDER BY n DESC, display ASC LIMIT 10"
    ).fetchall()

    verdicts = conn.execute(
        "SELECT verdict, COUNT(*) AS n FROM analyses "
        "GROUP BY verdict ORDER BY n DESC"
    ).fetchall()

    categories = conn.execute(
        "SELECT top_category, COUNT(*) AS n FROM analyses "
        "WHERE top_category IS NOT NULL GROUP BY top_category "
        "ORDER BY n DESC LIMIT 10"
    ).fetchall()

    return {
        "total_analyses": totals["analyses"] or 0,
        "average_score": round(totals["avg_score"], 2) if totals["avg_score"] else 0.0,
        "min_score": totals["min_score"] or 0.0,
        "max_score": totals["max_score"] or 0.0,
        "most_commonly_missing_skills": [dict(r) for r in most_missing],
        "most_commonly_matched_skills": [dict(r) for r in most_matched],
        "verdict_distribution": [dict(r) for r in verdicts],
        "top_categories": [dict(r) for r in categories],
    }
