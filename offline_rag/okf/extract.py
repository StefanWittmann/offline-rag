"""Permissive, light PDF extraction seam for the OKF build — replaces the prior
AGPL PyMuPDF chain (text + render) with pypdfium2 (text + render, BSD/Apache) and
pdfplumber (MIT, figure-page signals). No okf/agent coupling, so it lifts wholesale
into the private pdf2okf builder. The exactness invariant (uniserv -> 40 records)
holds because the deterministic counter keys on version-bearing *lines*, not markdown
headings, so per-page plain text from pypdfium2 is sufficient.
"""
from __future__ import annotations

import io
import logging
import os
import re
from typing import NamedTuple

import pdfplumber
import pypdfium2 as pdfium
from PIL import Image

_FIGURE_RE = re.compile(r"\b(Abb|Abbildung|Fig|Figure|Bild)\b", re.IGNORECASE)
_CAPTION_RE = re.compile(r"^(?:Abb|Abbildung|Fig|Figure|Bild)\.?\s*\d+", re.IGNORECASE)
_TOC_RE = re.compile(r"\binhaltsverzeichnis\b|^\s*index\s*$", re.IGNORECASE | re.MULTILINE)
# Dotted-leader count that marks an INDEX/TOC page. The heading match (above) is the primary
# signal; the leader count is the fallback for an unlabelled index. It is set HIGH (25) on
# purpose: technical-manual DATA tables routinely use leader dots too ("Zündeinstellung .... 12 V"),
# so a low threshold false-vetoes genuine spec/maintenance tables (the Harley pages 26/99/100 the
# ground truth labels as figures: 5..19 leaders), while a real alphabetical index runs to 30..200.
_TOC_DOT_LEADERS = 25


def _looks_like_toc(text: str) -> bool:
    """A table-of-contents / index page: an explicit heading, or MANY dotted leaders
    ('Kapitel ........ 12'). Never a figure — and the dotted leaders are what drive the VLM
    into a generation runaway, so they must be vetoed before the vision pass."""
    if _TOC_RE.search(text[:200]):
        return True
    return len(re.findall(r"\.{4,}", text)) >= _TOC_DOT_LEADERS


def _caption_words(words):
    """Yield (label, x_center, y_center) for caption-like runs. Joins a marker word with the
    next word so a split 'Abb.' + '196' is caught as 'Abb. 196'."""
    out = []
    for i, w in enumerate(words):
        single = w["text"]
        joined = f"{single} {words[i + 1]['text']}" if i + 1 < len(words) else single
        for cand in (single, joined):
            if _CAPTION_RE.match(cand):
                out.append((cand, (w["x0"] + w["x1"]) / 2.0, (w["top"] + w["bottom"]) / 2.0))
                break
    return out


def nearest_caption(words, bbox):
    """Nearest caption-like label to a region bbox (points): inside the region's x-range and
    at/below the region top, closest to the region bottom. None if none / bbox None."""
    if not bbox:
        return None
    x0, top, x1, bottom = bbox
    best, best_d = None, float("inf")
    for label, cx, cy in _caption_words(words):
        if x0 - 10 <= cx <= x1 + 10 and cy >= top - 10:
            d = abs(cy - bottom)
            if d < best_d:
                best, best_d = label, d
    return best


def _line_words(words, cy, tol):
    """Words whose vertical centre is within `tol` of `cy`, left-to-right."""
    out = [w for w in words if abs((w["top"] + w["bottom"]) / 2.0 - cy) <= tol]
    return sorted(out, key=lambda w: w["x0"])


def nearest_caption_line(words, bbox):
    """The FULL caption line nearest a region bbox: (line text, line bbox in points). Extends
    `nearest_caption` (which returns only the 'Abbildung N' label) to the whole line so the
    descriptive part ('Softail Deuce (FXSTD/I) - Linke Seitenansicht') is captured. None when
    there is no caption / bbox is None."""
    if not bbox:
        return None
    x0, top, x1, bottom = bbox
    best_cy, best_d = None, float("inf")
    for _label, cx, cy in _caption_words(words):
        if x0 - 10 <= cx <= x1 + 10 and cy >= top - 10:
            d = abs(cy - bottom)
            if d < best_d:
                best_cy, best_d = cy, d
    if best_cy is None:
        return None
    heights = [w["bottom"] - w["top"] for w in words if w["bottom"] > w["top"]]
    tol = min((sum(heights) / len(heights) / 2.0), 10.0) if heights else 6.0
    rx0, _rtop, rx1, _rbot = bbox
    margin = 0.25 * (rx1 - rx0) + 6.0
    line = [w for w in _line_words(words, best_cy, tol)
            if rx0 - margin <= (w["x0"] + w["x1"]) / 2.0 <= rx1 + margin]
    if not line:
        return None
    text = " ".join(w["text"] for w in line)
    cbox = (min(w["x0"] for w in line), min(w["top"] for w in line),
            max(w["x1"] for w in line), max(w["bottom"] for w in line))
    return text, cbox


# A numbered SUB-section heading line like "6.12 Sitzbankentriegelung" (requires at least one
# ".NN" so chapter lines like "6 BEDIENUNG" and value lines like "6.12 bar" are NOT split points;
# the trailing capital rules out "6.12 bar").
_SECTION_HEADING = re.compile(r"^\d{1,2}(?:\.\d{1,2}){1,3}\s+[A-ZÄÖÜ]")


def _line_tops(words, x0, x1, top, bottom, tol=3.0):
    """Reconstruct text lines within the bbox from extract_words() → [(top_y, text)] sorted by y.
    Words are grouped into a line when their `top` falls in the same `tol`-rounded band."""
    groups: dict = {}
    for w in words:
        if not (top <= w["top"] <= bottom):
            continue
        if w["x0"] < x0 - 2 or w["x0"] > x1 + 2:
            continue
        g = groups.setdefault(round(w["top"] / tol), {"top": w["top"], "words": []})
        g["words"].append((w["x0"], w["text"]))
    lines = [(g["top"], " ".join(t for _, t in sorted(g["words"]))) for g in groups.values()]
    return sorted(lines)


def split_region_at_headings(words, bbox, *, min_sub_h=40.0, max_subs=4):
    """Split a figure region's bbox at INTERIOR numbered section headings (e.g. '6.12 …'), so a
    region that merges several manual sections becomes one tight crop per section. The first
    heading is the region's own heading; each later heading at least `min_sub_h` below the region
    top starts a new sub-region (slivers are suppressed). Returns `[(bbox, None)]` unchanged when
    fewer than two headings are present or no valid split point exists — `None` signals the caller
    to use the normal caption logic."""
    x0, top, x1, bottom = bbox
    heads = [(y, txt) for y, txt in _line_tops(words, x0, x1, top, bottom)
             if _SECTION_HEADING.match(txt)]
    if len(heads) < 2:
        return [(bbox, None)]
    cuts = [(y, txt) for (y, txt) in heads if y - top >= min_sub_h][:max_subs - 1]
    if not cuts:
        return [(bbox, None)]
    subs: list[tuple[tuple, str]] = []
    prev_y, prev_head = top, heads[0][1]
    for y, txt in cuts:
        if y - prev_y >= min_sub_h:
            subs.append(((x0, prev_y, x1, y), prev_head))
            prev_y, prev_head = y, txt
    if bottom - prev_y >= min_sub_h:
        subs.append(((x0, prev_y, x1, bottom), prev_head))
    return subs if len(subs) >= 2 else [(bbox, None)]


def _extend_bbox_to_caption(bbox, caption_bbox, page_h, *, max_band_frac=0.06):
    """Extend a region bbox DOWN to include a caption line directly below it, bounded to
    `max_band_frac` of page height so it can't swallow following content. Only extends (never
    shrinks); widens x to fit a caption that overhangs the region."""
    x0, top, x1, bottom = bbox
    cx0, _ctop, cx1, cbottom = caption_bbox
    if cbottom <= bottom:
        return bbox
    new_bottom = min(cbottom, bottom + max_band_frac * page_h)
    return (min(x0, cx0), top, max(x1, cx1), new_bottom)


def _extend_bbox_to_text_columns(bbox, words, *, vpad=4.0):
    """Grow a region bbox HORIZONTALLY to include text whose vertical band overlaps the region —
    so an explanatory text column BESIDE the figure (e.g. instructions to its left) is cropped
    WITH it instead of being sliced through. `detect_regions` boxes only image/vector objects, so
    a figure with a side text column otherwise crops to the image alone and the VLM transcribes
    left-clipped lines ("…en Seite des …"). Vertical extent is unchanged — the v0.107 per-section
    split stays tight; only the left/right edges grow to the adjacent text at the same height."""
    x0, top, x1, bottom = bbox
    band = [w for w in words if w["bottom"] > top - vpad and w["top"] < bottom + vpad]
    if not band:
        return bbox
    return (min(x0, min(w["x0"] for w in band)), top,
            max(x1, max(w["x1"] for w in band)), bottom)


def extract_page_texts(pdf_path: str) -> list[str]:
    """One plain-text string per page, in page order (replaces the prior
    page-chunked markdown text extraction)."""
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        out: list[str] = []
        for i in range(len(pdf)):
            page = pdf[i]
            textpage = page.get_textpage()
            out.append(textpage.get_text_range())
        return out
    finally:
        pdf.close()


def _page_qualifies(text, *, raster_cov_total: float,
                    raster_spanning: bool, nvec: int, thr_raster_cov: float,
                    thr_vector_objs: int, word_limit: int, blank_words: int = 8) -> bool:
    """The BORN-DIGITAL figure gate. Distinguishes a GENUINE figure from page-spanning DECORATION
    on a text page (the rcov>=raster_cov leak that admitted full-bleed background/warning pages).

    This predicate assumes the born-digital regime (uniserv/OM/Multistrada): figures are BOUNDED
    rasters on a white page (low coverage, not page-spanning), while decoration is a full-bleed
    image on a text-dense page. SCANNED docs (every page a full-page raster + OCR text layer)
    invert this premise and are handled by a SEPARATE path — see `is_scanned_pdf` /
    `_scanned_page_qualifies` and the routing in `figure_page_indices` / `figure_regions`; this
    predicate is never called on a doc detected as scanned.

    Verdicts:
      • TOC/index page                                   → drop (never a figure; runaway risk)
      • blank-ish page (no text, no raster/vector ink, no figure marker)   → drop
      • meaningful raster ink past the threshold, EITHER bounded (NOT page-spanning, incl. a page
        TILED with several small images) OR a sparse-text full-page image                → KEEP
      • sparse-text page with a dense vector drawing (nvec >= thr_vector_objs) or an Abb./Fig.
        marker — covers a sparse full-bleed captioned figure too; spec TABLES are text-dense so
        the word cap still excludes them                 → KEEP

    NB the meaningful-ink test keys on `raster_cov_total` (the SUM over images), not
    the largest single image: a genuine figure page is often TILED with several small images
    (the OM Schlaufe pages: total 0.12, largest single only 0.04) — keying on the largest
    alone would drop them. `raster_spanning` (derived by the caller from `_raster_signals`)
    keeps a page-spanning raster only when its text is sparse (`words <= word_limit`) — a
    text-dense full-bleed page is decoration, dropped.

    NB the blank-ish guard exempts pages bearing a figure marker (`_FIGURE_RE`): a 3-word
    'Abb. 3 Maßzeichnung' caption page is below `blank_words` yet is a real figure, not blank.
    """
    words = len(text.split())
    if _looks_like_toc(text):
        return False
    if (words <= blank_words and raster_cov_total < thr_raster_cov and nvec < thr_vector_objs
            and not _FIGURE_RE.search(text)):
        return False
    if raster_cov_total >= thr_raster_cov and (not raster_spanning or words <= word_limit):
        return True                                         # bounded figure OR sparse full-page image
    if words <= word_limit and (nvec >= thr_vector_objs or bool(_FIGURE_RE.search(text))):
        return True
    return False


def _raster_signals(page) -> tuple[float, float, bool]:
    """(total raster coverage, largest single-image coverage, is-the-largest-image page-spanning).
    Page-spanning = the image fills >= 85% of BOTH page dimensions AND >= half the page area —
    i.e. a full-bleed background/border, not a bounded figure."""
    page_area = (page.width * page.height) or 1.0
    cov_total = cov_max = 0.0
    spanning = False
    for im in page.images:
        cov = abs((im["x1"] - im["x0"]) * (im["bottom"] - im["top"])) / page_area
        cov_total += cov
        if cov > cov_max:
            cov_max = cov
            spanning = ((im["x1"] - im["x0"]) >= 0.85 * page.width
                        and (im["bottom"] - im["top"]) >= 0.85 * page.height and cov >= 0.5)
    return cov_total, cov_max, spanning


def _scanned_page_frac() -> float:
    """Fraction of full-page-raster pages above which a doc is treated as SCANNED (OKF_SCANNED_PAGE_FRAC)."""
    try:
        return float(os.getenv("OKF_SCANNED_PAGE_FRAC", "0.6"))
    except (TypeError, ValueError):
        return 0.6


def _scanned_blank_words() -> int:
    """Word count at/below which a SCANNED page is treated as blank and dropped (OKF_SCANNED_BLANK_WORDS).
    Set small (default 2): on a scan, geometry can't separate figure from text, so recall is protected
    by keeping every non-empty page — the smallest real-figure pages carry ~3 OCR words, so a value of
    2 drops only the truly-empty pages (0-2 words) while keeping the 3-word captioned figures."""
    try:
        return int(os.getenv("OKF_SCANNED_BLANK_WORDS", "2"))
    except (TypeError, ValueError):
        return 2


def _image_only_max_words() -> int:
    """Total extracted-text word count at/below which a SCANNED doc is treated as IMAGE-ONLY
    (phone photos / a no-OCR scan): the blank-page veto is bypassed and EVERY page goes to the
    VLM, because there is no text layer to judge a page blank (OKF_IMAGE_ONLY_MAX_WORDS, default 8)."""
    try:
        return int(os.getenv("OKF_IMAGE_ONLY_MAX_WORDS", "8"))
    except (TypeError, ValueError):
        return 8


def is_image_only_pdf(pdf_path: str, page_texts: list[str], *, scanned: bool | None = None) -> bool:
    """True when the doc is a full-page-raster scan with essentially NO text layer — phone photos
    or a no-OCR scan. Such pages carry their content only in the image, so the scanned blank-word
    veto (which drops every text-less page) must be bypassed and every page sent to the VLM.
    Detected as: is_scanned_pdf AND total extracted words <= OKF_IMAGE_ONLY_MAX_WORDS."""
    if scanned is None:
        scanned = is_scanned_pdf(pdf_path)
    if not scanned:
        return False
    total = sum(len((t or "").split()) for t in (page_texts or []))
    return total <= _image_only_max_words()


def is_scanned_pdf(pdf_path: str, *, page_frac: float | None = None) -> bool:
    """True when the doc is a SCANNED PDF: at least `OKF_SCANNED_PAGE_FRAC` (default 0.6) of its
    pages have their LARGEST single image page-spanning (the `_raster_signals` notion: >= 85% of
    BOTH page dimensions AND >= half the page area). A scanned manual is a full-page raster + an
    OCR text layer on every page, which inverts the born-digital geometry gate (a spanning page is
    decoration to drop on born-digital, but a figure to keep on a scan) — so the callers route it
    to `_scanned_page_qualifies` instead. One cheap pdfplumber metadata pass (no render)."""
    if page_frac is None:
        page_frac = _scanned_page_frac()
    spanning = total = 0
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            total += 1
            if _raster_signals(page)[2]:
                spanning += 1
    return total > 0 and (spanning / total) >= page_frac


def _scanned_page_qualifies(text: str, *, blank_words: int) -> bool:
    """Scanned-doc figure gate: on a full-page-raster scan, geometry CANNOT separate a figure from
    text, so KEEP every page EXCEPT the two universal vetoes — a TOC/index page (`_looks_like_toc`;
    the dotted-leader runaway risk) or a near-empty page (`words <= blank_words`). RECALL is the
    protected metric here: the blank threshold sits just below the smallest real-figure OCR word
    count so no labelled figure is dropped. The Task-1 output cap bounds the cost of keeping the
    rest (clean figure-vs-text discrimination on scans is a deferred Phase-2 item)."""
    if _looks_like_toc(text):
        return False
    if len(text.split()) <= blank_words:
        return False
    return True


def _page_is_figure(page, text: str, *, scanned: bool, blank_words: int,
                    raster_cov: float, vector_objs: int, word_limit: int,
                    image_only: bool = False) -> bool:
    """Single source of truth for 'does this page get a vision pass'.

    Image-only (photos / no-OCR scan): keep EVERY page (no text layer to gate on; the VLM
      provides the content).
    Scanned docs: keep all except TOC/blank pages (`_scanned_page_qualifies`).
    Born-digital: region-aware geometry predicate (`_page_qualifies`).

    Called from BOTH `figure_page_indices` (doc-level gate) and `figure_regions`
    (per-page selection) so that the two can never silently diverge — predicate drift
    would cause the doc-level gate to skip pages the per-page selection would keep,
    producing a silent zero-figure ingest."""
    if image_only:
        return True
    if scanned:
        return _scanned_page_qualifies(text, blank_words=blank_words)
    cov_total, _cov_max, spanning = _raster_signals(page)
    nvec = len(page.lines) + len(page.curves) + len(page.rects)
    return _page_qualifies(text, raster_cov_total=cov_total, raster_spanning=spanning,
                           nvec=nvec, thr_raster_cov=raster_cov,
                           thr_vector_objs=vector_objs, word_limit=word_limit)


def figure_page_indices(pdf_path: str, page_texts: list[str], *, raster_cov: float = 0.10,
                        vector_objs: int = 60, word_limit: int = 120) -> list[int]:
    """Pages worth a vision pass. Routes on the document regime detected ONCE per doc:

      • BORN-DIGITAL (the common case): the region-aware `_page_qualifies` predicate over per-page
        signals (`_raster_signals` coverage/spanning + vector-object count) — keeps bounded raster
        figures and sparse full-page diagrams, drops TOC/index, blank, page-spanning decoration on
        text pages, and text-dense spec tables.
      • SCANNED (`is_scanned_pdf`): geometry can't separate figure from text, so `_scanned_page_qualifies`
        keeps every page except TOC/index and near-blank pages (recall-protected).

    `page_texts` is reused (no re-extract). Delegates per-page routing to `_page_is_figure`
    (the shared single source of truth) so this function and `figure_regions` can never
    silently diverge on which pages qualify."""
    scanned = is_scanned_pdf(pdf_path)
    image_only = is_image_only_pdf(pdf_path, page_texts, scanned=scanned)
    blank_words = _scanned_blank_words()
    selected: list[int] = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page_texts[i] if i < len(page_texts) else (page.extract_text() or "")
            if _page_is_figure(page, text, scanned=scanned, blank_words=blank_words,
                               raster_cov=raster_cov, vector_objs=vector_objs,
                               word_limit=word_limit, image_only=image_only):
                selected.append(i)
    return selected


def resolve_figure_thresholds(word_limit: int = 120) -> tuple[float, int, int]:
    """Env-tuned figure-gate thresholds (raster_cov, vector_objs, word_limit). OKF_FIG_* override
    the defaults so prod tuning governs BOTH the doc-level signature gate (figure_page_indices) and
    the per-page figure selection (figure_concepts) — they MUST agree, else the gate can skip pages
    figure_concepts would have kept (silent zero-figure ingest)."""
    try:
        raster_cov = float(os.getenv("OKF_FIG_RASTER_COV", "0.10"))
    except (TypeError, ValueError):
        raster_cov = 0.10
    try:
        vector_objs = int(os.getenv("OKF_FIG_VECTOR_OBJS", "60"))
    except (TypeError, ValueError):
        vector_objs = 60
    try:
        word_limit = int(os.getenv("OKF_FIG_WORD_LIMIT", str(word_limit)))
    except (TypeError, ValueError):
        pass
    return raster_cov, vector_objs, word_limit


class FigureRegion(NamedTuple):
    page_index: int
    bbox: tuple | None      # (x0, top, x1, bottom) in points; None = full page
    caption: str | None


def _region_boxes(page):
    """Visual-element bboxes (points, top-origin) on a page: raster images + vector objects.
    Text chars are deliberately excluded — they spread across the page and would bloat the
    region back to ~full-page."""
    out = []
    for im in page.images:
        out.append((im["x0"], im["top"], im["x1"], im["bottom"]))
    for obj in (list(page.lines) + list(page.curves) + list(page.rects)):
        out.append((obj["x0"], obj["top"], obj["x1"], obj["bottom"]))
    return out


def figure_regions(pdf_path, page_texts, *, raster_cov=0.10, vector_objs=60, word_limit=120,
                   enabled=True, gap_frac=0.02, min_area_frac=0.02, border_span=0.85,
                   pad_frac=0.01, max_regions=6, band_max_h_frac=0.09, band_min_w_frac=0.30,
                   caption_band_frac=0.06):
    """One FigureRegion per detected figure region across the doc. Routes on the SAME regime
    detection as `figure_page_indices` (born-digital `_page_qualifies` vs scanned
    `_scanned_page_qualifies`) — the shared-predicate invariant, kept in lockstep so the doc-level
    gate never skips a page the per-page selection would keep. A qualifying page with 0 regions
    (e.g. a full-page scan), a rotated page, or enabled=False yields ONE full-page region
    (bbox=None) so we never regress to no-figure."""
    out: list[FigureRegion] = []
    _log = logging.getLogger("offline_rag.okf")
    scanned = is_scanned_pdf(pdf_path)
    image_only = is_image_only_pdf(pdf_path, page_texts, scanned=scanned)
    blank_words = _scanned_blank_words()
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            try:
                text = page_texts[i] if i < len(page_texts) else (page.extract_text() or "")
                if not _page_is_figure(page, text, scanned=scanned, blank_words=blank_words,
                                       raster_cov=raster_cov, vector_objs=vector_objs,
                                       word_limit=word_limit, image_only=image_only):
                    continue
                if not enabled or getattr(page, "rotation", 0):
                    out.append(FigureRegion(i, None, None))     # rotated → render full page (coords skew)
                    continue
                regions = detect_regions(_region_boxes(page), page.width, page.height,
                                         gap_frac=gap_frac, min_area_frac=min_area_frac,
                                         border_span=border_span, pad_frac=pad_frac,
                                         max_regions=max_regions,
                                         band_max_h_frac=band_max_h_frac,
                                         band_min_w_frac=band_min_w_frac)
                if not regions:
                    out.append(FigureRegion(i, None, None))     # full-page fallback
                    continue
                words = page.extract_words()
                for bbox in regions:
                    for sub_bbox, heading in split_region_at_headings(words, bbox):
                        # Grow horizontally to the text column beside the figure so the adjacent
                        # explanatory text isn't sliced off the crop (the "left texts missing" bug).
                        sub_bbox = _extend_bbox_to_text_columns(sub_bbox, words)
                        if heading is not None:        # section-split sub-region: heading is its caption
                            out.append(FigureRegion(i, sub_bbox, heading))
                            continue
                        cap = nearest_caption_line(words, sub_bbox)
                        if cap is None:
                            out.append(FigureRegion(i, sub_bbox, None))
                            continue
                        text, cbox = cap
                        sub_bbox = _extend_bbox_to_caption(sub_bbox, cbox, page.height,
                                                           max_band_frac=caption_band_frac)
                        out.append(FigureRegion(i, sub_bbox, text))
            except Exception:
                _log.warning("figure_regions: skipping page %d due to error", i, exc_info=True)
    return out


def render_page_png(pdf_path: str, page_index: int, dpi: int = 160) -> bytes:
    """Render one page to PNG bytes at scale = dpi/72 (matches the prior
    160-DPI pixmap render)."""
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        bitmap = pdf[page_index].render(scale=dpi / 72.0)
        pil = bitmap.to_pil()
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        return buf.getvalue()
    finally:
        pdf.close()


def crop_page_png(full_png, bbox_points, dpi: int = 160):
    """Crop a rendered full-page PNG to bbox (pdfplumber points). bbox None / degenerate /
    out-of-bounds → the full image bytes unchanged."""
    if not bbox_points:
        return full_png
    img = Image.open(io.BytesIO(full_png)).convert("RGB")
    s = dpi / 72.0
    x0, top = max(0, int(bbox_points[0] * s)), max(0, int(bbox_points[1] * s))
    x1, bottom = min(img.width, int(bbox_points[2] * s)), min(img.height, int(bbox_points[3] * s))
    if x1 - x0 < 2 or bottom - top < 2:
        return full_png
    buf = io.BytesIO()
    img.crop((x0, top, x1, bottom)).save(buf, format="PNG")
    return buf.getvalue()


def _image_ahash(png: bytes, size: int = 8) -> int:
    """64-bit average hash: downscale to size x size grayscale, bit = pixel > mean.
    Cheap visual fingerprint for collapsing repeated figures before paying for a VLM call."""
    img = Image.open(io.BytesIO(png)).convert("L").resize((size, size))
    pixels = list(img.getdata())
    mean = sum(pixels) / len(pixels)
    bits = 0
    for px in pixels:
        bits = (bits << 1) | (1 if px > mean else 0)
    return bits


def ahash_distance(a: int, b: int) -> int:
    """Hamming distance between two average hashes (0 = identical)."""
    return bin(a ^ b).count("1")


def _merge_boxes(boxes, gap):
    """Greedy union-merge to a fixpoint: two boxes join when their gap-expanded rects overlap."""
    work = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        out: list[list[float]] = []
        for b in work:
            placed = False
            for o in out:
                if (b[0] - gap <= o[2] and o[0] - gap <= b[2]
                        and b[1] - gap <= o[3] and o[1] - gap <= b[3]):
                    o[0], o[1] = min(o[0], b[0]), min(o[1], b[1])
                    o[2], o[3] = max(o[2], b[2]), max(o[3], b[3])
                    placed = changed = True
                    break
            if not placed:
                out.append(list(b))
        work = out
    return [tuple(b) for b in work]


def detect_regions(boxes, page_w, page_h, *, gap_frac=0.02, min_area_frac=0.02,
                   min_w_frac=0.10, min_h_frac=0.05, border_span=0.85, pad_frac=0.01,
                   max_regions=6, band_max_h_frac=0.09, band_min_w_frac=0.30):
    """Cluster visual-element bboxes (points, top-origin (x0,top,x1,bottom)) into figure
    regions: drop page-spanning layout (borders/rules), gap-merge, keep significant clusters,
    pad + clamp, order top->bottom/left->right, cap count. Empty list when nothing significant."""
    page_area = (page_w * page_h) or 1.0
    kept = [b for b in boxes
            if (b[2] - b[0]) < border_span * page_w and (b[3] - b[1]) < border_span * page_h]
    if not kept:
        return []
    merged = _merge_boxes(kept, gap_frac * page_w)
    sig = [c for c in merged
           if (c[2] - c[0]) * (c[3] - c[1]) >= min_area_frac * page_area
           and (c[2] - c[0]) >= min_w_frac * page_w
           and (c[3] - c[1]) >= min_h_frac * page_h
           and not ((c[3] - c[1]) < band_max_h_frac * page_h          # drop wide-short banners
                    and (c[2] - c[0]) > band_min_w_frac * page_w)]
    px, py = pad_frac * page_w, pad_frac * page_h
    out = [(max(0.0, c[0] - px), max(0.0, c[1] - py),
            min(float(page_w), c[2] + px), min(float(page_h), c[3] + py)) for c in sig]
    out.sort(key=lambda c: (round(c[1], 1), round(c[0], 1)))
    return out[:max_regions]
