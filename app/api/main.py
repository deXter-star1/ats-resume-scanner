"""
FastAPI application entry point.

Run:  uvicorn app.api.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import logging
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse

from ..db import store
from .routes import VERSION, router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s %(name)s  %(message)s",
)
log = logging.getLogger("ats")


@asynccontextmanager
async def lifespan(app: FastAPI):
    store.init_db()
    log.info("Database ready at %s", store.DEFAULT_DB_PATH)

    # Warm the taxonomy and embedding backend at startup rather than paying
    # the regex-compile and scipy-import cost inside the first user request.
    from ..core.embeddings import get_backend, warmup
    from ..core.taxonomy import get_taxonomy

    tax = get_taxonomy()
    backend = get_backend()
    log.info("Taxonomy loaded: %d skills (v%s)", len(tax.skills), tax.version)
    log.info("Semantic backend: %s", backend.name)

    timings = warmup()
    log.info("Warmup complete: %s", timings)

    yield
    log.info("Shutting down.")


app = FastAPI(
    title="Advanced ATS Resume Scanner",
    version=VERSION,
    lifespan=lifespan,
    description=(
        "Analyzes a resume against a job description and returns an explainable "
        "ATS compatibility report.\n\n"
        "**Scoring is deterministic.** Every number is produced by weighted "
        "arithmetic over parsed facts, never by a language model, so the same "
        "inputs always yield the same score. A language model is used only to "
        "rewrite recommendation prose, and only when a key is configured."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten before any real deployment
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


UI_FILE = Path(__file__).resolve().parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
def root():
    """Serve the web UI. Falls back to the API docs if the file is absent."""
    if UI_FILE.exists():
        return FileResponse(UI_FILE, media_type="text/html")
    return RedirectResponse(url="/docs")
