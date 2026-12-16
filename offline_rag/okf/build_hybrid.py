"""Hybrid OKF build: the LLM infers the repeating-record SCHEMA dynamically (so it adapts
to ANY document type), and deterministic code applies it and counts ALL records (so the
count stays exhaustive and exact). This generalises build_deterministic beyond
version/release docs — the state-chat principle: the LLM finds the structure, the code
does the exhaustive work.

Layered for robustness (Approach 3 — deterministic-first):
  - record/list docs (confident repeating-record) → the proven deterministic path
    (build_deterministic.build): NO LLM, exact (uniserv → 40).
  - prose docs with enough headings → heading-based section split (build_sections).
  - residual → LLM infers (record_name, start_pattern); code splits + counts via
    build_inferred with the ROBUST bd.split_entries (_LEAD-tolerant), NOT the old
    naive _split.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone

from offline_rag.okf import build_deterministic as bd
from offline_rag.okf import identity
from offline_rag.okf.model import omlx_complete
from offline_rag.okf.okf import Concept

_SCHEMA_PROMPT = (
    "The text below is the START of a document that contains a REPEATING record "
    "(for example: a release, an invoice line item, a chapter, a product entry, a "
    "meeting). Identify the repeating record and the text pattern that marks the START "
    "of each record. Reply with ONLY a JSON object, no prose:\n"
    '{"record_name": "<singular noun>", "start_pattern": "<a Python regex for '
    're.MULTILINE matching the first line of each record>"}.\n\nDOCUMENT:\n')


def _body_sample(markdown: str, n: int = 4000) -> str:
    """Sample from the BODY, skipping the title page + table of contents, so the LLM infers
    the repeating record from real content (not the TOC). Falls back to skipping a leading
    fraction when there is no detectable TOC."""
    lines = markdown.splitlines()
    span = identity.detect_toc_region(markdown)
    start = (span[1] + 1) if span else max(0, len(lines) // 10)
    return "\n".join(lines[start:])[:n]


def infer_schema(markdown: str) -> tuple[str, str]:
    """LLM designs the structure: returns (record_name, start_pattern regex). Validates the
    regex compiles; falls back to ('section', markdown-heading) on any failure."""
    try:
        raw = omlx_complete(_SCHEMA_PROMPT + _body_sample(markdown))
        obj = json.loads(re.search(r"\{.*\}", raw, re.DOTALL).group())
        name = re.sub(r"\s+", "_", str(obj["record_name"]).strip().lower()) or "section"
        pattern = str(obj["start_pattern"])
        re.compile(pattern)  # validate it compiles
        return name, pattern
    except Exception:
        return "section", r"^#+\s"


def _slug(record_type: str, n: int, head: str) -> str:
    snip = re.sub(r"[^a-z0-9]+", "-", head.lower()).strip("-")[:40]
    return re.sub(r"-+", "-", f"{record_type}-{n:03d}-{snip}").strip("-")


def _records_from_segments(markdown: str, segments: list[str], record_type: str,
                           product: str) -> list[Concept]:
    """Deterministic (no LLM): build one Concept per already-split segment + a product
    overview. The exhaustive-counting half, shared between records_from_schema and
    build_inferred. Deduplicates by slug (derived from each segment's first non-empty
    line) so markdown-marker variants of the same heading don't produce duplicates."""
    build_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    records: list[Concept] = []
    seen: set[str] = set()
    for n, seg in enumerate(segments, 1):
        head = next((ln for ln in seg.splitlines() if ln.strip()), "")
        clean = head.strip("#>*- ").strip()
        slug = _slug(record_type, n, clean)
        if slug in seen:
            continue
        seen.add(slug)
        records.append(Concept(
            type=record_type,
            path=f"{record_type}s/{slug}.md",
            title=clean[:80] or f"{record_type} {n}",
            description=clean[:160],
            tags=[record_type, product],
            timestamp=build_ts,
            body=seg,
            extra={"index": n},
            links=[f"/product/{product}.md"]))
    overview = Concept(
        type="product", path=f"product/{product}.md", title=product.capitalize(),
        description=f"{product} — {len(records)} {record_type} records.",
        tags=[product, "product"], timestamp=build_ts,
        body=f"# {product}\n\n{len(records)} {record_type} records (LLM-inferred schema).",
        links=[f"/{r.path}" for r in records])
    return [overview, *records]


def records_from_schema(markdown: str, record_type: str, start_pattern: str,
                        product: str) -> list[Concept]:
    """Deterministic (no LLM): apply a known schema → one Concept per record + a product
    overview. This is the exhaustive-counting half, tested independently of the LLM.
    Uses the robust bd.split_entries (line-anchored, no naive re.compile+finditer)."""
    segments = bd.split_entries(markdown, [start_pattern])
    return _records_from_segments(markdown, segments, record_type, product)


# Markdown heading OR numbered heading (1-2 digit section numbers like "1", "2.3", NOT model
# numbers like "701") OR an ALL-CAPS standalone line. Applied via the robust split_entries
# (line-anchored, _LEAD-tolerant), NOT a naive finditer — the spike's "B" winner.
# Note: \d{1,2} (not \d+) is intentional — it avoids matching product model numbers (e.g.
# "701 Supermoto") which look like numbered headings but are cover-page identity text.
HEADING_PATTERN = (
    r"^(?:" + bd._LEAD + r"#{1,6}\s+\S"
    r"|" + bd._LEAD + r"\d{1,2}(?:\.\d{1,2}){0,3}\s+[A-ZÄÖÜ].{2,60}$"
    r"|[A-ZÄÖÜ][A-ZÄÖÜ /-]{4,60}$)"
)
_PROSE_MIN_SECTIONS = 6   # below this, headings are too sparse → fall through to the residual


def split_by_headings(markdown: str) -> list[str]:
    """Segment prose on its OWN headings via the robust splitter (reuse, don't reinvent).
    Skips the TOC region first so dot-leader entries and ALL-CAPS page-header repeats (e.g.
    'INHALTSVERZEICHNIS') are never matched as section headings."""
    span = identity.detect_toc_region(markdown)
    if span is not None:
        lines = markdown.splitlines()
        body = "\n".join(lines[:span[0]] + lines[span[1] + 1:])
    else:
        body = markdown
    return bd.split_entries(body, [HEADING_PATTERN])


_MAX_SECTION_CHARS = 6000   # generic size-bound: a section larger than this (heading detection
# missed interior structure — Multistrada 25 KB, Harley 17 KB sections) is split further at line
# boundaries so no single concept buries a fact. Doc-type-agnostic; healthy sections (≤ a few KB)
# are untouched. NOT applied to records (those stay atomic for the exact count moat).


def _bound_segments(segments: list[str], max_chars: int = _MAX_SECTION_CHARS) -> list[str]:
    """Split any oversized segment at LINE boundaries, grouping lines up to `max_chars` (never
    cuts mid-line, keeps the heading with its first chunk). Generic — no doc-type assumption."""
    out: list[str] = []
    for seg in segments:
        if len(seg) <= max_chars:
            out.append(seg)
            continue
        cur: list[str] = []
        size = 0
        for line in seg.splitlines(keepends=True):
            while len(line) > max_chars:        # a single line longer than the bound (rare) —
                if cur:                          # hard-split so a concept is never left unbounded
                    out.append("".join(cur))
                    cur, size = [], 0
                out.append(line[:max_chars])
                line = line[max_chars:]
            if size and size + len(line) > max_chars:
                out.append("".join(cur))
                cur, size = [], 0
            cur.append(line)
            size += len(line)
        if cur:
            out.append("".join(cur))
    return out


def build_sections(markdown: str, segments: list[str], product: str) -> list[Concept]:
    """One type:section Concept per heading-delimited segment + a type:product overview with the
    title/cover page folded in (identity grounding)."""
    build_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    sections: list[Concept] = []
    seen: set[str] = set()
    for n, seg in enumerate(segments, 1):
        head = next((ln for ln in seg.splitlines() if ln.strip()), "")
        clean = head.strip("#>*- ").strip()
        slug = _slug("section", n, clean)
        if slug in seen:
            continue
        seen.add(slug)
        sections.append(Concept(
            type="section", path=f"sections/{slug}.md",
            title=clean[:80] or f"section {n}", description=clean[:160],
            tags=["section", product], timestamp=build_ts, body=seg,
            extra={"index": n}, links=[f"/product/{product}.md"]))
    # Find the line index of the first segment's heading so title_page_text captures the
    # cover page (product name, year, etc.) that precedes the numbered sections.
    first_section_line = 0
    if segments:
        seg0_head = next((ln for ln in segments[0].splitlines() if ln.strip()), "")
        for i, ln in enumerate(markdown.splitlines()):
            if ln.strip() == seg0_head.strip() and ln.strip():
                first_section_line = i
                break
    title_page = identity.title_page_text(markdown, first_section_line)
    title = identity.overview_title(title_page, product)
    note = f"{len(sections)} sections (own-headings)."
    body = f"# {title}\n\n{title_page}\n\n---\n\n{note}" if title_page else f"# {product}\n\n{note}"
    overview = Concept(
        type="product", path=f"product/{product}.md", title=title,
        description=(title_page.splitlines()[0].strip() if title_page else product)[:160],
        tags=[product, "product"], timestamp=build_ts, body=body,
        links=[f"/{c.path}" for c in sections])
    return [overview, *sections]


_CAPS_HEADING = r"^[A-ZÄÖÜ][A-ZÄÖÜ0-9 ,\-/]{3,70}$"   # an ALL-CAPS heading line on its own


def _single_concept(markdown: str, product: str) -> list[Concept]:
    """Last resort for a structureless plain-text doc (no inferable schema, no ALL-CAPS
    headings): ONE section concept holding the whole body + a product overview. Built directly,
    NOT via split — a per-line-matching fallback pattern would explode the doc into one concept
    per line. Replaces the old dead '^#+' fallback that yielded 0 records."""
    build_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    head = next((ln for ln in markdown.splitlines() if ln.strip()), product)
    clean = head.strip("#>*- ").strip()
    section = Concept(
        type="section", path="sections/section-001.md",
        title=clean[:80] or product, description=clean[:160],
        tags=["section", product], timestamp=build_ts, body=markdown,
        extra={"index": 1}, links=[f"/product/{product}.md"])
    overview = Concept(
        type="product", path=f"product/{product}.md", title=product.capitalize(),
        description=f"{product} — 1 section record.", tags=[product, "product"],
        timestamp=build_ts, body=f"# {product}\n\n1 section (whole document).",
        links=[f"/{section.path}"])
    return [overview, section]


_MIN_VERSION_RECORDS = 8  # a real release-notes doc has MANY version headings; a handful of
# date-/number-like tokens (e.g. "16.06", "SPX 7.501") is not one — route those to the LLM
# schema instead. uniserv has 40, the daytrader briefings ≤3, so the gap is comfortable.


_MAX_RECORD_FRAC = 0.15   # a genuine record-list partitions the doc EVENLY; if a single record
# holds more than this fraction, the inferred pattern is spurious and the bulk got lumped into one
# giant "record" — a prose doc mis-detected. Doc-type-agnostic (uniserv's largest record is 8% of
# the doc; prose manuals forced into records hit 36–52%). The 15% cap has wide margin either way.


def is_record_doc(markdown: str) -> bool:
    """Confident repeating-record/list doc (the deterministic count moat).

    Generic, structure-agnostic gate (NOT a per-doc-type heuristic): a real record/list doc
    partitions the document EVENLY — every record is a small slice (uniserv: 40 releases, the
    largest 8% of the doc). A prose document mis-detected as records (a manual whose phone numbers
    or inspection intervals trip the pattern inference) lumps the bulk into ONE giant record
    (Multistrada 42%, Husqvarna 52%, Harley 36%). So require BOTH enough distinct records AND that
    no single record dominates — uniformity, measured on the real split, not phrase counting."""
    md_pp = bd._preprocess(markdown)
    patterns = bd.infer_entry_patterns(md_pp)
    if patterns == bd.GENERIC_FALLBACK:
        return False
    segs = bd.split_entries(md_pp, patterns)
    if len(bd._dedup(segs)) < _MIN_VERSION_RECORDS:
        return False
    return max((len(s) for s in segs), default=0) <= _MAX_RECORD_FRAC * len(md_pp)


_is_version_doc = is_record_doc   # back-compat for existing tests


def build_inferred(markdown: str, product: str) -> list[Concept]:
    """Residual (rare): one LLM-inferred boundary, applied through the ROBUST split_entries
    with _LEAD tolerance + dedup (NOT the old naive _split — that was the 23/40 regression).
    Falls back to the ALL-CAPS heading, then to a single whole-doc concept."""
    record_type, pattern = infer_schema(markdown)
    # Inject _LEAD tolerance: prepend bd._LEAD after the leading "^" so patterns like
    # "^Something" also match "## Something", "> Something", etc.  Patterns that don't start
    # with "^" are left as-is.  Use string slicing, NOT re.sub — the repl argument of
    # re.sub processes backslash escapes in the replacement string, so bd._LEAD's "\-" / "\s"
    # would raise PatternError as bad replacement escapes.
    robust = ("^" + bd._LEAD + pattern[1:]) if pattern.startswith("^") else pattern
    segs = bd.split_entries(markdown, [robust])
    if len(segs) < 2:
        segs = bd.split_entries(markdown, [r"^" + bd._LEAD + _CAPS_HEADING.lstrip("^")])
        record_type = "section"
    if len(segs) < 2:
        return _single_concept(markdown, product)
    return _records_from_segments(markdown, segs, record_type, product)


def build(markdown: str, *, product: str = "doc") -> list[Concept]:
    """Adaptive build (Approach 3): deterministic-first dispatcher.

    1. Record/list doc  → bd.build (deterministic, no LLM, exact count).
    2. Prose with ≥ _PROSE_MIN_SECTIONS headings → build_sections (section-per-heading).
    3. Residual          → build_inferred (LLM-inferred boundary, robust split).
    """
    if is_record_doc(markdown):
        return bd.build(markdown, product=product)
    segs = split_by_headings(markdown)
    if len(segs) >= _PROSE_MIN_SECTIONS:
        return build_sections(markdown, _bound_segments(segs), product)
    return build_inferred(markdown, product)
