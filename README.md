# Advanced ATS Resume Scanner

**Live demo:** https://ats-resume-scanner-mhgx.onrender.com
*(free tier — the first request may take ~50 seconds while the instance wakes)*

Analyzes a resume against a job description and produces an explainable ATS
compatibility report: a 0-100 score, a component-by-component breakdown, matched
and missing skills, resume quality analysis, and prioritized improvement
recommendations.

**Scoring is deterministic.** Every number is produced by weighted arithmetic
over parsed facts. No language model produces a score. Verified: 56 cases x 3
runs = 168 scoring runs, zero variance.

---

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python tests/smoke_api.py            # 37 checks
uvicorn app.api.main:app --reload
```

Then open **http://127.0.0.1:8000** for the web interface, or **http://127.0.0.1:8000/docs** for the API reference. Those addresses are local to whichever machine is running the server — to try the tool without installing anything, use the live demo linked at the top.

Then open **http://127.0.0.1:8000** for the web interface, or
**http://127.0.0.1:8000/docs** for the interactive API reference.

Or run everything with `./run.sh` (macOS/Linux).

Reproduce the evaluation:

```bash
python tests/generate_cases.py       # writes 56 labeled cases
python tests/evaluate.py             # ~35s, writes eval_report.json
```

Requires Python 3.10+. Tested on 3.12 and 3.13.

---

## Evaluation results

56 generated resume/JD pairs with ground-truth labels. Full output in
`samples/testcases/eval_report.json`.

| Dimension | Metric | Result |
|---|---|---|
| Skill extraction | precision / recall / F1 | **0.998 / 1.000 / 0.999** (55/56 exact) |
| JD skill parsing | required-skill precision / recall | 0.975 / 1.000 |
| Partial credit | fired on adjacent-role cases | 8/8 |
| Score consistency | unstable cases across 168 runs | **0** (max spread 0.0) |
| Score validity | mean by expected band | strong **86.1** > moderate **54.7** > poor **41.2** |
| Score validity | band accuracy | 89.3% |
| Recommendations | grounded / specific / with example | 94.0% / 92.3% / 86.3% |
| Quality separation | well-written vs badly-written resume | 96.6 vs 87.3 |

**Why cases are generated rather than hand-written.** Fifty hand-written pairs
would have no labels: you would know the resumes look plausible but not which
skills the extractor was *supposed* to find, so extraction accuracy could only
be eyeballed. Composing each document from templates with a known skill list
gives every case an exact expected-skills set, which turns the evaluation into a
measurement. The tradeoff: generated resumes are cleaner than real ones, so
extraction figures are an upper bound. Adversarial cases (unicode bullets,
skills split across differently-labelled sections) are included to push back on
that.

---

## Architecture

```
resume file ──► ingestion ──► resume_parser ──┐
 (pdf/docx/txt)                               │
                                              ├──► matcher ──┐
job description ──► jd_parser ────────────────┘              │
                                                             ├──► scoring ──► ATSReport
                              embeddings (semantic) ─────────┤
                              quality (readability/grammar) ─┤
                              categories (role fit) ─────────┤
                              recommender ───────────────────┘
```

| Module | Responsibility |
|---|---|
| `core/ingestion.py` | PDF/DOCX/TXT to normalized text. Column-split detection, DOCX table recovery, hyphenation repair |
| `core/taxonomy.py` | 157 skills with aliases, parent links, categories. Relation resolution with distance decay |
| `core/resume_parser.py` | Sections, contact, education, experience, projects, certifications, achievements |
| `core/jd_parser.py` | Required vs preferred split, experience/education requirements, ATS keywords |
| `core/matcher.py` | Resolves each JD skill against the resume; five-tier partial credit |
| `core/embeddings.py` | Chunk-level semantic similarity, pluggable backend |
| `core/scoring.py` | Deterministic weighted score with explainable breakdown |
| `core/quality.py` | Readability, structure, rule-based grammar, formatting |
| `core/categories.py` | Job category recommendation from weighted skill signals |
| `core/recommender.py` | Rule-based recommendations, optional LLM prose rewriting |
| `core/pipeline.py` | Orchestration: bytes in, report out |
| `db/store.py` | SQLite analysis history and cross-analysis aggregates |
| `api/` | FastAPI routes and schemas |

---

## API

Interactive docs at `/docs`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Web interface: upload a resume, paste a job description, read the report |
| GET | `/api/health` | Liveness, taxonomy size, active semantic backend |
| GET | `/api/taxonomy/skills` | The vocabulary the scanner recognizes |
| POST | `/api/resume/upload` | Parse a resume, no JD needed |
| POST | `/api/jd/analyze` | Parse a job description alone |
| POST | `/api/ats/score` | Full analysis from an uploaded file + JD |
| POST | `/api/ats/score-text` | Full analysis from raw text |
| POST | `/api/skills/gap` | Skill gap only |
| POST | `/api/recommendations` | Recommendations + assessment only |
| GET | `/api/history` | Paginated history, filter by email or min score |
| GET | `/api/history/{id}` | One stored analysis |
| DELETE | `/api/history/{id}` | Delete one |
| GET | `/api/stats` | Cross-analysis aggregates |

Example:

```bash
curl -X POST http://127.0.0.1:8000/api/ats/score-text \
  -H "Content-Type: application/json" \
  -d '{"resume_text": "...", "jd_text": "..."}'
```

---

## Scoring model

```
overall = 0.40 x skills
        + 0.20 x semantic similarity
        + 0.15 x keyword match
        + 0.15 x experience
        + 0.10 x education
```

Every component returns a `raw_score`, its `weight`, a human-readable
`explanation`, and a `details` dict, so the breakdown is auditable rather than a
black box.

### Partial credit

Skills are not binary. Each JD requirement resolves to the best available
evidence in the resume:

| Relation | Base credit | Example |
|---|---|---|
| exact | 1.00 | JD wants Python, resume says Python |
| fuzzy | 0.85 | typo or spacing variant |
| child | 0.60 | JD wants Python, resume shows Django |
| parent | 0.40 | JD wants Django, resume shows Python |
| sibling | 0.25 | JD wants PostgreSQL, resume shows MySQL |

Credit decays with tree distance: `base x 0.6^(hops-1)`. This matters. Without
decay, a resume saying only "machine learning" scored *higher* on LlamaIndex
than one listing LangChain, because generic ML is a technically-valid 4-hop
ancestor. Decay drops that to 0.086, below the 0.25 sibling credit, so LangChain
correctly wins.

### Relevance gate

Experience and education are pass/fail bars: clear them and you score 100 on
both regardless of whether you can do the job. That handed unrelated candidates
25 free points, averaging 55.8 against postings in the wrong field. When both
skills and semantic similarity fall below 30, the overall score is capped at 42
and the cap appears as a visible line in the breakdown.

---

## Deploying

The repo includes `render.yaml` for one-click deployment on Render's free tier.
Point Render at the repository and it picks up the config automatically.

Two caveats on the free tier: instances sleep after ~15 minutes of inactivity and
take roughly 50 seconds to wake, and the filesystem is ephemeral, so `ATS_DB_PATH`
points at `/tmp` and analysis history resets on every redeploy. Both are fine for
a demo link and unsuitable for production. `allow_origins` in `app/api/main.py` is
also set to `*` and should be narrowed before any real deployment.

## Web interface

Served at `/` as a single dependency-free HTML file: no build step, no CDN, no
npm. Drop in a PDF/DOCX/TXT, paste the posting, read the report.

The score is shown on a calibrated rail with the four verdict cut-offs (35 /
50 / 65 / 80) drawn as labelled ticks. Most resume tools show a number; the
thing candidates are never told is where the thresholds sit, so the rail shows
the score *and* the cut-offs it is being judged against. Quantitative output is
set in monospace and prose in the UI sans throughout, because the report has two
independent axes -- role fit and writing quality -- and the typography keeps
them visually distinct.

## Design decisions

**Deterministic scoring, LLM only for prose.** The assignment requires ATS score
consistency to be evaluated. A generative model asked to score the same resume
three times returns three different numbers. Rules decide *what* to recommend;
the optional LLM pass only rewrites wording, and `enrich_recommendations`
validates the array length and takes `category`/`priority` from the original
object regardless of what the model returns. Without an API key the rule output
ships unchanged.

**Semantic layer: chunk-level max-pooling, not whole-document cosine.** Encoding
an entire resume and JD into one vector each gives ~0.7 for almost any tech
resume against any tech JD; shared domain vocabulary swamps the fit signal. Each
JD requirement is instead matched against its best-covering resume passage, and
those maxima are averaged. This also explains itself: every requirement can
point at the resume line that covered it.

**LSA was tested and rejected.** TF-IDF + TruncatedSVD is the textbook approach
and it was measured:

| Backend | Matching JD | Mismatched (accounting) JD |
|---|---|---|
| TF-IDF + SVD | 0.572 | **0.615** (inverted) |
| Raw TF-IDF + taxonomy expansion | **0.166** | 0.000 |

On a few-dozen-chunk corpus SVD collapses everything into a low-rank space where
unrelated documents look similar. What replaced it is taxonomy-driven document
expansion: each chunk gets its skills' ancestors appended before vectorizing, so
"PyTorch" carries "Deep Learning, Machine Learning" with it. Set `use_svd=True`
in `_TfidfSvdBackend` to reproduce the failure.

**Pluggable embedding backend.** `sentence-transformers` (MiniLM) is used if
installed, otherwise the TF-IDF backend above. Each carries its own calibration
anchors, because raw cosine is not comparable across backends. The system never
hard-fails on a missing 2GB torch download. Install the stronger backend with
`pip install sentence-transformers`.

**Grammar without LanguageTool.** LanguageTool needs a Java runtime plus a
~200MB download, and it is tuned for prose: run it on resume bullets and it
flags every headline-style fragment ("Built pipeline reducing latency 40%") as a
sentence error. The rule set here targets what actually costs candidates
interviews instead: first-person pronouns, passive voice, responsibility-language
in place of achievement-language, tense drift within a role, unquantified bullets.

**stdlib sqlite3, not an ORM.** Two tables. An ORM would add a dependency and a
mapping layer without buying anything. The `skill_matches` table is normalized so
`/api/stats` answers "which skills are most often missing across all analyses"
with a `GROUP BY` rather than loading and walking every stored JSON blob.

**URL masking before skill extraction.** A `github.com/username` profile link
registered GitHub as a skill on 56/56 evaluation cases. URLs are masked first;
real mentions ("Tools: Git, GitHub") still extract normally. Precision went
0.889 to 1.000.

**Startup warmup.** scikit-learn's lazy scipy import sat inside `encode()`, so
the first scoring request took 12.3s while every subsequent one took ~50ms. One
throwaway encode at startup moves that off the request path.

---

## Known limitations

- Generated evaluation cases are cleaner than real resumes; extraction figures
  are an upper bound.
- The taxonomy covers 157 skills weighted toward software, data, and AI/ML. A
  resume in an uncovered domain will under-score. `/api/taxonomy/skills` shows
  the full vocabulary; extending it is a JSON edit.
- Scanned or image-only PDFs cannot be read. This is surfaced as a warning
  rather than silently returning an empty result, because real ATS software
  fails on them too.
- Keyword extraction is frequency-based over 1-2 grams. It has no notion of
  domain importance beyond section weighting.
- The relevance gate uses fixed thresholds (30 floor, 42 cap) chosen from the
  evaluation set, not learned.

---

## Project layout

```
ats_scanner/
├── app/
│   ├── core/          parsing, matching, scoring, quality, recommendations
│   ├── db/            sqlite history
│   └── api/           fastapi routes and schemas
├── app/api/static/    single-file web interface (no build step)
├── data/skills.json   157-skill taxonomy
├── samples/           example resume + JD, generated test cases, eval report
├── tests/
│   ├── smoke_api.py       35 API checks
│   ├── generate_cases.py  builds 56 labeled cases
│   └── evaluate.py        6-dimension evaluation harness
├── requirements.txt
└── run.sh
```

## Optional configuration

| Variable | Effect |
|---|---|
| `ATS_DB_PATH` | History database location (default `data/ats_history.db`) |
| `GEMINI_API_KEY` | Enables LLM rewriting of recommendation prose |
