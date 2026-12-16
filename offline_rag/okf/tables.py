# agent/app/okf/tables.py
"""Adaptive table-extraction seam for the OKF build. Detects tables with pdfplumber and
emits one `type: table` concept per table. Tier 1 (default) renders the pdfplumber grid
deterministically; Tier 2 (only when the header row is font-unreadable) has the 26B vision
model read the headers while pdfplumber values stay authoritative (vision reads, code verifies).

Self-contained (markdown/PDF in → Concept out); the only okf imports are Concept, the extract
render seam, and the injectable vision transcriber — so it lifts wholesale into pdf2okf, like
extract.py / vision.py."""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass

import pdfplumber

from offline_rag.okf.extract import render_page_png
from offline_rag.okf.okf import Concept

log = logging.getLogger("offline_rag.okf")

_DIGIT_SPLIT = re.compile(r"(\d)\s+(\d)")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


# Counts alphanumeric chars only (NOT spaces): spaces in a garbage cell must not inflate the ratio,
# so a font-broken header still classifies below the readability threshold.
def alnum_ratio(s: str | None) -> float:
    s = s or ""
    return sum(c.isalnum() for c in s) / len(s) if s else 0.0


def _row_text(row: list) -> str:
    return " ".join((c or "") for c in row)


def header_is_readable(rows: list[list], *, threshold: float = 0.6) -> bool:
    hdr = next((r for r in rows if any((c or "").strip() for c in r)), rows[0] if rows else [])
    return alnum_ratio(_row_text(hdr)) >= threshold


def _clean_cell(c: str | None) -> str:
    s = (c or "").replace("\n", " ").strip()
    # repair a single number split by a stray space ("2423,1 6" -> "2423,16"); applied twice
    # for a doubly-split token. Only digit↔digit joins, so non-numeric text is untouched.
    s = _DIGIT_SPLIT.sub(r"\1\2", s)
    s = _DIGIT_SPLIT.sub(r"\1\2", s)
    return re.sub(r"\s+", " ", s).strip()


def render_markdown(rows: list[list]) -> str:
    out: list[str] = []
    for r in rows:
        cells = [_clean_cell(c) for c in r]
        if alnum_ratio(" ".join(cells)) < 0.3:   # a fully-garbage row (decorative-font header)
            continue
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


_UNIT_CELL = re.compile(r"^(in\.?|mm|cm|m|kg|lbs?\.?|psi|bar|l|nm|°c|km/h|mph)$", re.IGNORECASE)
_MARKER = re.compile(r"^[○●◯•✓xX–—-]$")


def _is_units_row(cells: list[str]) -> bool:
    """A row whose FILLED cells are all unit tokens — the per-model pair declaration (and, when
    it appears mid-table, the start of a new glued block that terminates the unpivot)."""
    filled = [c for c in cells if c]
    return len(filled) >= 2 and all(_UNIT_CELL.match(c) or _is_units_pair(c) for c in filled)


def _is_units_pair(cell: str) -> bool:
    """A garbled merged pair like 'in. mm' (the glued second Harley block) still counts as
    units-ish so it terminates the block instead of parsing as data."""
    parts = cell.split()
    return len(parts) >= 2 and all(_UNIT_CELL.match(p) for p in parts)


def _unpivot_value_pairs(header_cells: list[str], rows: list[list]) -> str:
    models = [h for h in header_cells[1:] if h]
    n = len(models)
    if n < 2:
        return ""
    units_idx = next((i for i, r in enumerate(rows) if _is_units_row(r)), None)
    if units_idx is None:
        return ""
    units = [c for c in rows[units_idx] if c]
    if len(units) != 2 * n or any(_is_units_pair(u) for u in units):
        return ""
    per_model: dict[str, list[str]] = {m: [] for m in models}
    for r in rows[units_idx + 1:]:
        if _is_units_row(r):
            break                                   # glued second block — stays raw-only
        label, values = (r[0] or "").strip(), [c for c in r[1:] if c != ""]
        if not label or len(values) != 2 * n:
            continue                                # non-conforming row: never guess
        for k, m in enumerate(models):
            v1, v2 = values[2 * k], values[2 * k + 1]
            per_model[m].append(f"- {label}: {v1} {units[2 * k]} / {v2} {units[2 * k + 1]}")
    if not any(per_model.values()):
        return ""
    blocks = [f"### {m}\n" + "\n".join(lines) for m, lines in per_model.items() if lines]
    return "\n\n".join(blocks)


def _unpivot_markers(header_cells: list[str], rows: list[list]) -> str:
    """Dot-matrix rows (label + ○/●/– marks) become one self-contained line per row, each mark
    paired with its column header — the Serviceplan's „welcher ● gehört zu alle 10.000 km" is
    unanswerable from the raw grid once the stacked headers are garbled."""
    marker_rows = []
    for r in rows:
        label = (r[0] or "").strip()
        marks = list(r[1:])
        # Strip trailing empties to find the effective width for this row
        marks_stripped = list(marks)
        while marks_stripped and marks_stripped[-1] == "":
            marks_stripped.pop()
        if label and marks_stripped and all(m == "" or _MARKER.match(m) for m in marks_stripped) \
                and any(_MARKER.match(m or "") for m in marks_stripped):
            # Store the original marks (with trailing empties) so alignment with headers is preserved
            marker_rows.append((label, marks))
    if not marker_rows:
        return ""
    width = max(len(m) for _l, m in marker_rows)
    headers = [h for h in header_cells if h]
    if len(headers) == width + 1:
        headers = headers[1:]                        # header row carried a label-column header
    if len(headers) != width:
        return ""                                    # count mismatch: never guess
    lines = []
    for label, marks in marker_rows:
        pairs = [f"{headers[i]} {m}" for i, m in enumerate(marks) if m]
        if pairs:
            lines.append(f"- {label}: " + " · ".join(pairs))
    return "\n".join(lines)


def _pretty_label(label: str) -> str:
    """'alle10.000km' → 'alle 10.000 km' (kerned staircase lines come back space-less)."""
    s = re.sub(r"(?<=[a-zäöüß])(?=\d)", " ", label, flags=re.IGNORECASE)
    s = re.sub(r"(?<=[\d.])(?=[a-zäöüß])", " ", s, flags=re.IGNORECASE)
    return s.strip()


def _staircase_from_words(words: list[dict], bbox: tuple) -> list[str]:
    """Pure core of staircase_headers: group `words` (pdfplumber dicts) into lines, find the
    longest run of consecutive SHORT lines in the table's top-right band whose x0 moves strictly
    monotonically with top — the diagonal staircase of interval labels. Returns the labels in
    LEFT→RIGHT column order (ascending x0), [] if no run of >= 3 lines is found."""
    x0b, topb, x1b, botb = bbox
    mid = x0b + (x1b - x0b) / 2
    lines: dict[int, list[dict]] = {}
    for w in words:
        if topb - 2 <= w["top"] and w["bottom"] <= botb and x0b <= w["x0"] and w["x1"] <= x1b + 2:
            lines.setdefault(round(w["top"] / 3), []).append(w)
    cands: list[tuple[float, str]] = []          # (x0, text) per short right-band line, top order
    for key in sorted(lines):
        ws = sorted(lines[key], key=lambda w: w["x0"])
        text = "".join(w["text"] for w in ws)
        if 0 < len(text) <= 24 and ws[0]["x0"] > mid:
            cands.append((ws[0]["x0"], text))
        else:
            cands.append(None)                   # breaks any run crossing a data row
    best: list[tuple[float, str]] = []
    run: list[tuple[float, str]] = []
    for c in cands:
        if c is None:
            run = []
            continue
        if run and not (c[0] < run[-1][0] or c[0] > run[-1][0]):   # equal x0: not a staircase
            run = []
        elif run and len(run) >= 2:
            asc = run[1][0] > run[0][0]
            if (c[0] > run[-1][0]) != asc:
                run = [run[-1]]                  # direction flip: restart from the last line
        run.append(c)
        if len(run) > len(best):
            best = list(run)
    if len(best) < 3:
        return []
    return [_pretty_label(t) for _x, t in sorted(best, key=lambda c: c[0])]


def staircase_headers(pdf_path: str, page_index: int, bbox: tuple) -> list[str]:
    """Column headers of a dot-matrix table read GEOMETRICALLY: each interval label is a short
    horizontal line arranged as a staircase over its marker column, so ascending x0 IS the
    left→right column order — the deterministic ground truth the VLM's top-down stack reading
    comes back INVERTED against (measured on the OM Serviceplan). Best-effort: [] on any error."""
    try:
        with pdfplumber.open(pdf_path) as doc:
            return _staircase_from_words(doc.pages[page_index].extract_words(), bbox)
    except Exception:  # noqa: BLE001 — geometry is best-effort; caller falls back to no markers
        return []


def _marker_header_degenerate(rows: list[list]) -> bool:
    """True for a dot-matrix table whose header is STRUCTURALLY garbled: marker rows exist
    (label + >=3 marker glyphs) but no row above the first marker row spans the marker columns
    (all have <=2 filled cells — the stacked-interval-labels shape). Font-readability
    (header_is_readable) cannot see this: the stacked labels are perfectly alphanumeric."""
    cleaned = [[_clean_cell(c) for c in r] for r in rows]
    marker_idx = None
    for i, r in enumerate(cleaned):
        label = r[0] if r else ""
        rest = r[1:]
        if label and sum(1 for m in rest if _MARKER.match(m)) >= 3:
            marker_idx = i
            break
    if marker_idx is None:
        return False
    if marker_idx == 0:
        return True
    for r in cleaned[:marker_idx]:
        if sum(1 for c in r if c) >= 3:
            return False                        # a candidate header row spans the columns
    return True


def unpivot_matrix(header_cells: list[str], rows: list[list],
                   stair_headers: list[str] | None = None) -> str:
    """Deterministic matrix unpivot: marry the VLM-read column headers with pdfplumber's values
    into self-contained per-model facts. Exact-column-count guards — no match ⇒ "" (the caller's
    output stays byte-identical). The synthesis previously had to COUNT unlabeled `in. | mm`
    column pairs and misattributed models (the FXSTDI eval misses)."""
    if not rows:
        return ""
    cleaned = [[_clean_cell(c) for c in r] for r in rows]
    if header_cells:
        value_pairs = _unpivot_value_pairs(header_cells, cleaned)
        if value_pairs:
            return value_pairs
    # Marker (○/●) emission needs the true left→right column order. GEOMETRY provides it
    # (staircase_headers: ascending x0); the same exact-count guard applies. The VLM header
    # order stays gated off by default — measured INVERTED on real data (top-down stack read) —
    # and remains only as the explicit OKF_UNPIVOT_MARKERS override.
    if stair_headers:
        out = _unpivot_markers(stair_headers, cleaned)
        if out:
            return out
    if header_cells and _env_int("OKF_UNPIVOT_MARKERS", 0) != 0:
        return _unpivot_markers(header_cells, cleaned)
    return ""


_TABELLE_CAP = re.compile(r"^\s*Tabelle\s+\d+", re.IGNORECASE)
_NUM = re.compile(r"\d[\d.,]*\d|\d")
_CAVEAT = ("> Hinweis: Spaltenzuordnung aus Vision; im Originaldokument sind die Spaltenköpfe "
           "nicht maschinenlesbar — bei Unsicherheit als Wertebereich lesen.")


def caption_title(caption: str, fallback: str) -> str:
    return caption.strip() if _TABELLE_CAP.match(caption or "") else fallback


def _slug(s: str) -> str:
    base = re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", (s or "").lower())).strip("-")
    return base[:60] or "tabelle"


def _nums(text: str) -> list[str]:
    return _NUM.findall(text or "")


def _vlm_header_cells(vlm_markdown: str) -> list[str]:
    for line in (vlm_markdown or "").splitlines():
        if "|" in line and not set(line) <= set("| -:"):     # first non-separator pipe row
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            return [c for c in cells if c]
    return []


_STAIR_LABEL = ("**Aufgeschlüsselt (Spaltenzuordnung: Treppen-Header aus der Seitengeometrie × "
                "pdfplumber-Markern):**")


def reconcile(pdf_rows: list[list], vlm_markdown: str,
              stair_headers: list[str] | None = None) -> tuple[str, float]:
    pdf_nums = _nums(" ".join(_row_text(r) for r in pdf_rows))
    if pdf_nums:
        vlm_blob = vlm_markdown or ""
        hits = sum(1 for n in pdf_nums if n in vlm_blob)
        confidence = hits / len(pdf_nums)
    else:
        confidence = 0.0
    header_cells = _vlm_header_cells(vlm_markdown)
    parts: list[str] = []
    if header_cells:
        parts.append("**Modell-Spalten (Vision):** " + " · ".join(header_cells))
    unpivot = unpivot_matrix(header_cells, pdf_rows, stair_headers=stair_headers) \
        if (header_cells or stair_headers) else ""
    if unpivot and stair_headers and not _unpivot_value_pairs(
            header_cells, [[_clean_cell(c) for c in r] for r in pdf_rows]):
        # Marker unpivot: the raw dot grid is unreadable anyway, and the answer synthesis packs
        # only the first _FULL_CAP chars of a concept — the mapping must come FIRST to be seen.
        parts.append(_STAIR_LABEL + "\n\n" + unpivot)
        parts.append(render_markdown(pdf_rows))
    else:
        parts.append(render_markdown(pdf_rows))
        if unpivot:
            parts.append("**Aufgeschlüsselt (Spaltenzuordnung: Code aus Vision-Köpfen × "
                         "pdfplumber-Werten):**\n\n" + unpivot)
    if confidence < 0.5:
        parts.append(_CAVEAT)
    return "\n\n".join(p for p in parts if p), confidence


@dataclass
class DetectedTable:
    page_index: int
    rows: list[list]
    bbox: tuple
    caption: str


def _caption_above(page, bbox) -> str:
    top = bbox[1]
    words = [w for w in page.extract_words() if w["bottom"] <= top + 1]
    if not words:
        return ""
    words.sort(key=lambda w: -w["bottom"])
    line_bottom = words[0]["bottom"]
    line = sorted((w for w in words if abs(w["bottom"] - line_bottom) < 3), key=lambda w: w["x0"])
    return " ".join(w["text"] for w in line)[:80]


def detect_tables(pdf_path: str, *, min_rows: int | None = None,
                  min_cols: int | None = None) -> list[DetectedTable]:
    min_rows = _env_int("OKF_TABLE_MIN_ROWS", 3) if min_rows is None else min_rows
    min_cols = _env_int("OKF_TABLE_MIN_COLS", 2) if min_cols is None else min_cols
    out: list[DetectedTable] = []
    with pdfplumber.open(pdf_path) as doc:
        for i, page in enumerate(doc.pages):
            for tbl in page.find_tables():
                rows = tbl.extract()
                if len(rows) < min_rows or max((len(r) for r in rows), default=0) < min_cols:
                    continue
                out.append(DetectedTable(i, rows, tuple(tbl.bbox), _caption_above(page, tbl.bbox)))
    return out


def _value_sig(rows: list[list]) -> frozenset:
    """Frozenset of numeric tokens across the table — the dedup key for repeated tables."""
    return frozenset(_nums(" ".join(_row_text(r) for r in rows)))


def table_concepts(pdf_path, *, exclude_pages=frozenset(), hdr_alnum: float | None = None,
                   max_vlm: int | None = None, vlm_enabled: bool | None = None,
                   transcribe=None, on_progress=None) -> list[Concept]:
    hdr_alnum = _env_float("OKF_TABLE_HDR_ALNUM", 0.6) if hdr_alnum is None else hdr_alnum
    max_vlm = _env_int("OKF_TABLE_MAX_VLM", 30) if max_vlm is None else max_vlm
    if vlm_enabled is None:
        vlm_enabled = _env_int("OKF_TABLE_VLM_ENABLED", 1) != 0
    if transcribe is None:
        from offline_rag.okf import vision
        transcribe = vision.transcribe_table

    try:
        detected = detect_tables(pdf_path)
    except Exception:  # noqa: BLE001 — never fail ingest on table detection
        log.warning("okf table: detect_tables failed for %s", pdf_path, exc_info=True)
        return []
    out: list[Concept] = []
    seen_sig: set[frozenset] = set()
    vlm_used = 0
    for k, d in enumerate(detected):
        if on_progress is not None:
            try:
                on_progress(k + 1, len(detected))
            except Exception:  # noqa: BLE001 — progress is best-effort; never fail the build
                pass
        try:
            if d.page_index in exclude_pages:
                continue
            sig = _value_sig(d.rows)
            if sig and sig in seen_sig:
                continue
            seen_sig.add(sig)
            title = caption_title(d.caption, f"Tabelle (Seite {d.page_index})")
            tier, confidence, body = 1, None, render_markdown(d.rows)
            marker_table = _marker_header_degenerate(d.rows)
            stair = staircase_headers(pdf_path, d.page_index, d.bbox) if marker_table else []
            if vlm_enabled and (not header_is_readable(d.rows, threshold=hdr_alnum)
                                or marker_table) and vlm_used < max_vlm:
                try:
                    png = render_page_png(pdf_path, d.page_index)
                    vlm_md = transcribe(png)
                    vlm_used += 1
                    body, confidence = reconcile(d.rows, vlm_md, stair_headers=stair)
                    tier = 2
                except Exception:  # noqa: BLE001 — vision failure degrades to Tier-1 body
                    log.warning("okf table: vision transcription failed for page %d", d.page_index,
                                exc_info=True)
            slug = _slug(title)
            extra = {"page": d.page_index, "tier": tier, "confidence": confidence}
            if _STAIR_LABEL in body:
                extra["table_kind"] = "schedule"     # retrieval partitions these for "wann/Intervall"
            out.append(Concept(
                type="table", path=f"tables/p{d.page_index:04d}-{k:02d}-{slug}.md", title=title[:80],
                description=title[:160], tags=["table"], body=body,
                extra=extra))
        except Exception:  # noqa: BLE001 — skip one bad table, never fail the whole pass
            log.warning("okf table: skipped a table (page %s)", getattr(d, "page_index", "?"), exc_info=True)
            continue
    if vlm_used > 0 and vlm_used >= max_vlm:
        log.info("okf table: vision budget cap %d reached", max_vlm)
    return out
