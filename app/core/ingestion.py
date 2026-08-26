"""
Document ingestion: PDF / DOCX / TXT -> normalized plain text.

Two things matter here and both are ATS-relevant:

1. Multi-column PDF resumes. Naive extractors interleave columns and produce
   word salad. We detect a column split by clustering word x-positions and
   extract each column separately when the gap is convincing.

2. Extraction failure IS a finding. A PDF that yields almost no text is a
   scanned image, which real ATS software cannot read either. We surface that
   as a warning rather than silently returning an empty string.
"""
from __future__ import annotations

import io
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED = {".pdf", ".docx", ".txt", ".md"}
MIN_CHARS_PER_PAGE = 120          # below this, assume the page is an image


@dataclass
class IngestResult:
    text: str
    source_format: str
    pages: int = 1
    warnings: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# Public entry points
# --------------------------------------------------------------------------

def ingest_path(path: str | Path) -> IngestResult:
    p = Path(path)
    if p.suffix.lower() not in SUPPORTED:
        raise ValueError(f"Unsupported format '{p.suffix}'. Supported: {sorted(SUPPORTED)}")
    return ingest_bytes(p.read_bytes(), p.name)


def ingest_bytes(data: bytes, filename: str) -> IngestResult:
    """Primary entry point — this is what the FastAPI upload route calls."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        result = _read_pdf(data)
    elif ext == ".docx":
        result = _read_docx(data)
    elif ext in (".txt", ".md"):
        result = _read_txt(data)
    else:
        raise ValueError(f"Unsupported format '{ext}'. Supported: {sorted(SUPPORTED)}")

    result.text = normalize_text(result.text)
    if len(result.text.split()) < 40:
        result.warnings.append(
            "Very little text extracted. If this is a scanned or image-based resume, "
            "most ATS parsers will also fail to read it. Re-export as a text-based PDF."
        )
    return result


# --------------------------------------------------------------------------
# PDF
# --------------------------------------------------------------------------

def _read_pdf(data: bytes) -> IngestResult:
    warnings: list[str] = []
    try:
        import pdfplumber
    except ImportError:
        return _read_pdf_pypdf(data, ["pdfplumber unavailable; used pypdf fallback"])

    chunks: list[str] = []
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            n_pages = len(pdf.pages)
            for page in pdf.pages:
                page_text = _extract_pdf_page(page)
                if len(page_text.strip()) < MIN_CHARS_PER_PAGE:
                    warnings.append(f"Page {page.page_number} yielded little text (possible image).")
                chunks.append(page_text)
    except Exception as exc:                                  # noqa: BLE001
        return _read_pdf_pypdf(data, [f"pdfplumber failed ({exc}); used pypdf fallback"])

    if n_pages > 2:
        warnings.append(f"Resume is {n_pages} pages. Most recruiters expect 1-2.")

    return IngestResult(
        text="\n".join(chunks),
        source_format="pdf",
        pages=n_pages,
        warnings=warnings,
        meta={"extractor": "pdfplumber"},
    )


def _extract_pdf_page(page) -> str:
    """Extract one page, splitting columns when a vertical gutter is detected."""
    words = page.extract_words(use_text_flow=False, keep_blank_chars=False)
    if not words:
        return page.extract_text() or ""

    split_x = _detect_column_split(words, page.width)
    if split_x is None:
        return page.extract_text() or ""

    left = page.crop((0, 0, split_x, page.height)).extract_text() or ""
    right = page.crop((split_x, 0, page.width, page.height)).extract_text() or ""
    return left + "\n" + right


def _detect_column_split(words: list[dict], page_width: float) -> float | None:
    """
    Look for a vertical band in the middle 40-60% of the page that no word
    crosses. If found and both sides carry real content, that's a gutter.
    """
    if len(words) < 40:
        return None

    lo, hi = page_width * 0.35, page_width * 0.65
    band_width = page_width * 0.03
    x = lo
    while x < hi:
        crossing = sum(1 for w in words if w["x0"] < x + band_width and w["x1"] > x)
        if crossing == 0:
            left = sum(1 for w in words if w["x1"] <= x)
            right = sum(1 for w in words if w["x0"] >= x + band_width)
            # Both columns must hold at least 20% of the words to count.
            if left > len(words) * 0.20 and right > len(words) * 0.20:
                return x + band_width / 2
        x += page_width * 0.01
    return None


def _read_pdf_pypdf(data: bytes, warnings: list[str]) -> IngestResult:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    text = "\n".join((p.extract_text() or "") for p in reader.pages)
    return IngestResult(
        text=text,
        source_format="pdf",
        pages=len(reader.pages),
        warnings=warnings,
        meta={"extractor": "pypdf"},
    )


# --------------------------------------------------------------------------
# DOCX
# --------------------------------------------------------------------------

def _read_docx(data: bytes) -> IngestResult:
    from docx import Document

    doc = Document(io.BytesIO(data))
    parts: list[str] = [p.text for p in doc.paragraphs]

    # Table content is where a lot of resume data hides, and where naive
    # parsers lose it entirely.
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append("  ".join(dict.fromkeys(cells)))  # dedupe merged cells

    warnings: list[str] = []
    if doc.tables:
        warnings.append(
            f"Resume uses {len(doc.tables)} table(s). Some older ATS parsers "
            "mangle table layouts; a single-column layout is safer."
        )

    return IngestResult(
        text="\n".join(parts),
        source_format="docx",
        pages=max(1, len("\n".join(parts)) // 3000),
        warnings=warnings,
        meta={"extractor": "python-docx", "tables": len(doc.tables)},
    )


# --------------------------------------------------------------------------
# TXT
# --------------------------------------------------------------------------

def _read_txt(data: bytes) -> IngestResult:
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            return IngestResult(text=data.decode(enc), source_format="txt",
                                meta={"encoding": enc})
        except UnicodeDecodeError:
            continue
    return IngestResult(
        text=data.decode("utf-8", errors="replace"),
        source_format="txt",
        warnings=["File had undecodable bytes; replaced them."],
        meta={"encoding": "utf-8/replace"},
    )


# --------------------------------------------------------------------------
# Normalization
# --------------------------------------------------------------------------

_BULLETS = r"[\u2022\u25AA\u25CF\u25E6\u2023\u2043\u00B7\u2219\u30FB\uF0B7\u2013\u2014]"
_LIGATURES = {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl"}


def normalize_text(text: str) -> str:
    """
    Make text comparable across formats. Anything that changes here changes
    downstream scores, so keep it deterministic and boring.
    """
    if not text:
        return ""

    text = unicodedata.normalize("NFKC", text)
    for lig, repl in _LIGATURES.items():
        text = text.replace(lig, repl)

    # Smart punctuation -> ASCII
    text = (text.replace("\u2018", "'").replace("\u2019", "'")
                .replace("\u201c", '"').replace("\u201d", '"')
                .replace("\u00a0", " "))

    # Bullets become a uniform marker so the parser can find list items.
    text = re.sub(_BULLETS, "-", text)

    # Repair PDF hyphenation across line breaks: "engi-\nneering" -> "engineering"
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
