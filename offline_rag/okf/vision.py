"""Vision path: render a PDF page and have the multimodal model read it — recovering label↔value pairs that live in technical DRAWINGS and
TABLES, which text/OCR extraction loses (e.g. a motorcycle's width printed only as a callout
in a dimension drawing). Used to enrich figure-dominant pages so diagram specs become
answerable in the chat.
"""
from __future__ import annotations

import base64
import io
import logging
import os
import re
import time
from pathlib import Path

from PIL import Image

from offline_rag.okf import extract
from langchain_core.messages import HumanMessage

from offline_rag.okf.model import omlx_message
from offline_rag.okf.okf import Concept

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


def _fit_pixel_budget(png: bytes, max_pixels: int) -> bytes:
    """Downscale a PNG so width*height <= max_pixels (Qwen's ~1280-token budget). No-op if already
    within budget, max_pixels<=0, or the bytes aren't a valid image. PNG kept (crisp line-art).
    Returns the SAME object on no-op."""
    if max_pixels <= 0:
        return png
    try:
        img = Image.open(io.BytesIO(png))
        w, h = img.size
    except (Image.UnidentifiedImageError, OSError):
        return png
    if w * h <= max_pixels:
        return png
    scale = (max_pixels / (w * h)) ** 0.5
    img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


_VISION_PROMPT = (
    "Read this document page. Transcribe its text, AND for every technical drawing, diagram "
    "or table, PAIR each number/measurement with the dimension it belongs to, labelled in "
    "BOTH German and English, e.g. 'Breite/width: 1020 mm', 'Länge/length: 2301 mm', "
    "'Höhe/height: 1387 mm', 'Radstand/wheelbase: 1565 mm'. Infer a callout's meaning from "
    "its position: a horizontal span in a FRONT view is a width (Breite); a horizontal span "
    "in a SIDE view is a length/wheelbase; a vertical span is a height (Höhe). Output plain "
    "text only, no preamble.")

_TABLE_PROMPT = (
    "Diese Seite enthält eine technische SPEZIFIKATIONS-TABELLE. Transkribiere die Tabelle als "
    "GitHub-Markdown. Die SPALTEN-KÖPFE sind oft Modell-/Variantencodes — lies sie so genau wie "
    "möglich aus dem BILD ab (verlass dich NICHT auf eingebetteten Text). Für jede Zeile halte "
    "Zeilenlabel und alle Spaltenwerte korrekt ausgerichtet. Beginne mit einer Kopfzeile, die "
    "ALLE Spaltenköpfe in Lesereihenfolge von links nach rechts enthält — auch Intervall-/"
    "Zeitangaben wie 'alle 10.000 km' sind Spaltenköpfe. Gib NUR die Markdown-Tabelle aus, "
    "keine Vorrede, kein LaTeX.")

_HANDWRITING_PROMPT = (
    "Transkribiere den handschriftlichen Text auf dieser Lernkarte bzw. Notiz exakt und "
    "vollständig auf Deutsch. Lies in natürlicher Reihenfolge von OBEN nach UNTEN. Übernimm "
    "Überschriften, Aufzählungen, Pfeile (→) und chemische Formeln (z. B. O₂, CO₂, H₂). "
    "Gib AUSSCHLIESSLICH den reinen transkribierten Text aus — keine Vorrede, keine Kommentare, "
    "kein LaTeX.")

_FIGURE_RE = re.compile(r"\b(Abb|Abbildung|Fig|Figure)\b", re.IGNORECASE)

_LATEX_TEXT = re.compile(r"\$?\\(?:small|text|mathrm|mathit)\s*\{([^}]*)\}\$?")
_BARE_MATH = re.compile(r"\$([^$]*)\$")


def render_page_png(pdf_path: str, page_index: int, dpi: int = 160) -> bytes:
    """Render a page to PNG. Delegates to the permissive extract seam (pypdfium2)."""
    return extract.render_page_png(pdf_path, page_index, dpi)


def _desc_model_name() -> str:
    """The VLM for normal images/diagrams: OKF_VISION_DESC_MODEL if set, else the chat model.
    Routed SEPARATELY from the table pass — Qwen-4B is best at spec tables but mislabels a normal
    dimension drawing (e.g. the Multistrada 'Maße' page), where the 26B labels correctly."""
    from offline_rag.config import OKF_VISION_DESC_MODEL, OMLX_MODEL
    return OKF_VISION_DESC_MODEL or OMLX_MODEL


def describe_page(png: bytes) -> str:
    """Multimodal read of a page image (NORMAL images/diagrams + PHOTOS) on the desc VLM
    (_desc_model_name — the chat model, NOT the table VLM). Pixel-budget capped at
    OKF_VISION_DESC_MAX_PIXELS (default 4_000_000 ≈ 2000×2000) — DELIBERATELY higher than the table
    path's Qwen budget so fine detail / small text on a photo isn't lost. The aggressive ~1 MP
    downscale is reserved for the Qwen table path (transcribe_table). Output-capped
    (OKF_VISION_DESC_MAX_TOKENS, default 768)."""
    png = _fit_pixel_budget(png, _env_int("OKF_VISION_DESC_MAX_PIXELS", 4_000_000))
    data_uri = "data:image/png;base64," + base64.b64encode(png).decode()
    msg = HumanMessage(content=[{"type": "text", "text": _VISION_PROMPT},
                                {"type": "image_url", "image_url": {"url": data_uri}}])
    return omlx_message(msg, max_tokens=_env_int("OKF_VISION_DESC_MAX_TOKENS", 768),
                        model_name=_desc_model_name())


def _strip_table_artifacts(md: str) -> str:
    s = _LATEX_TEXT.sub(r"\1", md or "")
    s = _BARE_MATH.sub(r"\1", s)
    return s.replace("\\small", "").replace("\\text", "").replace("$", "")


def transcribe_table(png: bytes) -> str:
    """Multimodal read of a spec-table page on the table VLM (Qwen, via omlx_message's
    OKF_VISION_MODEL default). This is the ONLY vision path that downscales — pixel-budget capped at
    OKF_VISION_MAX_PIXELS (default 1_003_520 ≈ Qwen's ~1280-token budget); the describe path
    keeps a higher resolution. Output-capped (OKF_VISION_TABLE_MAX_TOKENS, default 2048)."""
    png = _fit_pixel_budget(png, _env_int("OKF_VISION_MAX_PIXELS", 1_003_520))
    data_uri = "data:image/png;base64," + base64.b64encode(png).decode()
    msg = HumanMessage(content=[{"type": "text", "text": _TABLE_PROMPT},
                                {"type": "image_url", "image_url": {"url": data_uri}}])
    return _strip_table_artifacts(omlx_message(msg, max_tokens=_env_int("OKF_VISION_TABLE_MAX_TOKENS", 2048)))


def transcribe_handwriting(png: bytes) -> str:
    """Multimodal read of a HANDWRITTEN note / flashcard page on the Qwen table VLM
    (OKF_VISION_MODEL, Qwen-4B) — which transcribes German handwriting markedly better than the
    the describe path, whose dimension-pairing prompt is wrong for notes and which scrambled
    line order on a 4-bullet card. Keeps HIGH
    resolution (OKF_VISION_HW_MAX_PIXELS, default 4_000_000 ≈ 2000×2000) — small handwriting needs
    detail, so the ~1 MP table downscale would blur it. Output-capped (OKF_VISION_HW_MAX_TOKENS,
    default 1024). Pairs with photos.assemble_pdf's upright auto-orientation (orient.upright)."""
    png = _fit_pixel_budget(png, _env_int("OKF_VISION_HW_MAX_PIXELS", 4_000_000))
    data_uri = "data:image/png;base64," + base64.b64encode(png).decode()
    msg = HumanMessage(content=[{"type": "text", "text": _HANDWRITING_PROMPT},
                                {"type": "image_url", "image_url": {"url": data_uri}}])
    return omlx_message(msg, max_tokens=_env_int("OKF_VISION_HW_MAX_TOKENS", 1024))


def is_figure_page(page_text: str, word_limit: int = 120) -> bool:
    """A figure-DOMINANT page: it references a figure (Abb./Fig.) yet carries little prose, so
    its meaning lives in the drawing, not the text — worth a vision pass. Prose pages that
    merely cite a figure have far more words and are skipped (keeps vision calls bounded)."""
    return bool(_FIGURE_RE.search(page_text)) and len(page_text.split()) <= word_limit


def _measure_sig(desc: str) -> frozenset:
    """A figure's identity = its set of dimension tokens (e.g. '1020 mm', '40.16 in'). Two
    figures with the same measurements are the same drawing (a dimension diagram repeated for
    several market versions) — the dedup key, analogous to the deterministic build's
    (series, version, date)."""
    return frozenset(re.findall(r"\d[\d.,]*\s*(?:mm|cm|in)", desc.lower()))


_TABLE_MARKER = re.compile(r"\btabelle\b|\btable\b", re.IGNORECASE)


def _looks_like_table(page_text: str) -> bool:
    """True if a figure region's page reads as a SPEC TABLE — a `Tabelle`/`Table` caption, or a
    high density of numeric cells. Such a page must go to transcribe_table (which keeps each
    column's model label co-located with its row values) rather than describe_page (which dumps a
    multi-column table as an unlabeled measurement list — the FXSTD/I 2423/912-vs-2413/961 bug).
    Works on SCANNED docs, where pdfplumber's geometric detection finds no table so the table pass
    never reaches the page."""
    txt = page_text or ""
    if _TABLE_MARKER.search(txt):
        return True
    words = txt.split()
    if len(words) < 12:
        return False
    digits = len(re.findall(r"\d[\d.,/]+", txt))
    return digits >= 20 and digits >= 0.30 * len(words)


def _use_table_vlm(scanned: bool, page_text: str) -> bool:
    """Route a figure page to transcribe_table (vs describe_page): ONLY a SCANNED spec-table page.
    transcribe_table cures the column-garble of describe_page on scanned spec tables (FXSTD/I).
    On a BORN-DIGITAL doc the deterministic table pass already extracts real tables, so a
    born-digital figure page that merely looks table-ish is a DRAWING (e.g. a dimension diagram
    full of mm/inch numbers — the Multistrada „Maße" page), which describe_page reads correctly;
    routing it to transcribe_table produced an empty grid. Gating on `scanned` avoids that."""
    return scanned and _looks_like_table(page_text)


def figure_concepts(pdf_path: str, page_texts: list[str], image_dir: str | Path | None = None,
                    image_url_prefix: str = "", word_limit: int = 120, *,
                    max_figures: int | None = None, ahash_threshold: int | None = None,
                    on_progress=None) -> list[Concept]:
    """One `type: figure` concept per selected figure page (vision read + image link).
    Selection is now the light per-page signal set (extract.figure_page_indices) instead
    of the Abb-only heuristic, so inline/vector diagrams are caught. Cost is bounded:
      1) image-hash dedup drops near-duplicate pages BEFORE the VLM call,
      2) a hard max_figures cap bounds worst-case (logged when it bites),
      3) the existing measurement-signature dedup collapses semantic duplicates after.

    Knobs resolve from env at call time. OKF_MAX_FIGURES / OKF_AHASH_THRESHOLD use the
    `is None` pattern (an explicit kwarg overrides env); OKF_FIG_WORD_LIMIT overrides the
    `word_limit` param default so prod env-tuning wins:
      OKF_MAX_FIGURES (default 120), OKF_AHASH_THRESHOLD (6),
      OKF_FIG_RASTER_COV (0.10), OKF_FIG_VECTOR_OBJS (60), OKF_FIG_WORD_LIMIT (120).
    """
    max_figures = _env_int("OKF_MAX_FIGURES", 120) if max_figures is None else max_figures
    ahash_threshold = _env_int("OKF_AHASH_THRESHOLD", 6) if ahash_threshold is None else ahash_threshold
    raster_cov, vector_objs, word_limit = extract.resolve_figure_thresholds(word_limit)
    # Gate the table-VLM route on the document regime: transcribe_table is the cure for SCANNED
    # spec tables (FXSTD/I), where describe_page garbles the columns. On BORN-DIGITAL docs the
    # deterministic table pass already catches real tables, so a born-digital figure page that
    # merely looks table-ish (e.g. a dimension DRAWING full of mm/inch numbers — the Multistrada
    # „Maße" page) is a drawing, not a table, and reads correctly via describe_page.
    try:
        scanned = extract.is_scanned_pdf(pdf_path)
    except Exception:  # noqa: BLE001 — an unreadable PDF for the regime check defaults to
        scanned = False                # born-digital → describe_page (the safe, non-garbling path)
    # Image-only docs (phone photos of notes/flashcards) carry no text layer, so EVERY figure page
    # is a handwritten page: route them to the Qwen handwriting transcriber (transcribe_handwriting),
    # not the chat model's dimension-pairing describe path. Pairs with photos.assemble_pdf upright orientation.
    try:
        image_only = extract.is_image_only_pdf(pdf_path, page_texts, scanned=scanned)
    except Exception:  # noqa: BLE001 — regime check best-effort; default to the describe path
        image_only = False
    if image_dir:
        Path(image_dir).mkdir(parents=True, exist_ok=True)
    regions = extract.figure_regions(
        pdf_path, page_texts, raster_cov=raster_cov, vector_objs=vector_objs,
        word_limit=word_limit, enabled=_env_int("OKF_FIG_REGIONS_ENABLED", 1) != 0,
        gap_frac=_env_float("OKF_FIG_REGION_GAP", 0.02),
        min_area_frac=_env_float("OKF_FIG_REGION_MIN_AREA", 0.02),
        border_span=_env_float("OKF_FIG_BORDER_SPAN", 0.85),
        pad_frac=_env_float("OKF_FIG_REGION_PAD", 0.01),
        max_regions=_env_int("OKF_FIG_MAX_REGIONS_PER_PAGE", 6),
        band_max_h_frac=_env_float("OKF_FIG_BANNER_MAX_H", 0.09),
        band_min_w_frac=_env_float("OKF_FIG_BANNER_MIN_W", 0.30),
        caption_band_frac=_env_float("OKF_FIG_CAPTION_BAND", 0.06))

    # Wall-clock budget for the whole vision pass. A heavily-illustrated manual (e.g. 107/107
    # figure pages) would otherwise run ~28 min sequentially (oMLX can't parallelise vision) and
    # the build would never complete. When the budget is exceeded the pass stops with whatever it
    # has — the build always finalises; figures are best-effort enrichment (spec answers come from
    # the deterministic text/table pass). 0 or negative disables the budget.
    time_budget = _env_float("OKF_FIG_TIME_BUDGET_S", 180.0)
    t_start = time.monotonic()

    out: list[Concept] = []
    seen_sig: set[frozenset] = set()
    seen_hash: list[int] = []
    described = 0
    vlm_failures = 0
    # Single-slot page render cache: figure_regions emits a page's regions contiguously,
    # so only the CURRENT page's PNG ever needs to be held.  An unbounded dict would
    # accumulate tens–200 MB of full-page PNGs transiently (one per figure page).
    _slot_page: int | None = None
    _slot_png: bytes | None = None
    region_idx: dict[int, int] = {}
    for ri, region in enumerate(regions):
        if described >= max_figures:
            logging.getLogger("offline_rag.okf").info(
                "figure budget cap %d reached; %d regions left undescribed",
                max_figures, len(regions) - ri)
            break
        if described and time_budget > 0 and time.monotonic() - t_start > time_budget:
            logging.getLogger("offline_rag.okf").info(
                "figure time budget %.0fs reached after %d figures; %d regions left undescribed",
                time_budget, described, len(regions) - ri)
            break
        if on_progress is not None:
            try:
                on_progress(ri + 1, len(regions))
            except Exception:  # noqa: BLE001 — progress is best-effort; never fail the build
                pass
        i = region.page_index
        if i != _slot_page:
            try:
                _slot_png = render_page_png(pdf_path, i)
            except Exception:  # noqa: BLE001 — render failed; skip all regions on this page
                logging.getLogger("offline_rag.okf").warning(
                    "okf vision: render failed on page %d; skipping", i, exc_info=True)
                _slot_png = None
            _slot_page = i
        if _slot_png is None:
            continue
        try:
            crop = extract.crop_page_png(_slot_png, region.bbox)
        except Exception:  # noqa: BLE001 — crop failed; fall back to the full-page PNG
            logging.getLogger("offline_rag.okf").warning(
                "okf vision: crop failed on page %d (bbox %s); using full page",
                i, region.bbox, exc_info=True)
            crop = _slot_png
        h = extract._image_ahash(crop)
        if any(extract.ahash_distance(h, prev) <= ahash_threshold for prev in seen_hash):
            continue                                      # visual duplicate — skip before the VLM
        seen_hash.append(h)
        page_text = page_texts[i] if i < len(page_texts) else ""
        try:
            # A multi-column spec table dumped through describe_page loses its row/column labels
            # (an unlabeled measurement list); transcribe_table keeps each model's values labeled.
            # On scanned docs the table pass never reaches these pages (pdfplumber finds no table),
            # so route table-like regions to the table VLM here. BORN-DIGITAL table-ish figure pages
            # are drawings (real born-digital tables go through the deterministic table pass), so
            # they read correctly via describe_page — gating on `scanned` avoids the false positive.
            if image_only:
                desc = transcribe_handwriting(crop)
            elif _use_table_vlm(scanned, page_text):
                desc = transcribe_table(crop)
            else:
                desc = describe_page(crop)
        except Exception:  # noqa: BLE001 — one figure's VLM read failed; skip it but record why
            logging.getLogger("offline_rag.okf").warning(
                "okf vision: VLM read failed on page %d; skipping figure", i, exc_info=True)
            vlm_failures += 1
            continue
        described += 1
        sig = _measure_sig(desc)                          # semantic dedup on the VLM output
        if sig and sig in seen_sig:
            continue
        seen_sig.add(sig)
        r = region_idx.get(i, 0)
        region_idx[i] = r + 1
        heading = next((ln.strip("#>*- ").strip() for ln in page_text.splitlines() if ln.strip()), "")
        title = (region.caption or heading)[:80] or f"Figure (page {i})"
        body, resource = desc, None
        if image_dir:
            fname = f"page-{i:04d}-{r:02d}.png"
            (Path(image_dir) / fname).write_bytes(crop)
            resource = f"{image_url_prefix}/{fname}"
            body = f"{desc}\n\n![{region.caption or f'Seite {i}'}]({resource})"
        out.append(Concept(
            type="figure", path=f"figures/page-{i:04d}-{r:02d}.md",
            title=title,
            description=desc.splitlines()[0][:160] if desc.strip() else f"figure page {i}",
            resource=resource, tags=["figure"], body=body, extra={"page": i, "region": r}))
    if vlm_failures and vlm_failures >= max(3, described):
        logging.getLogger("offline_rag.okf").warning(
            "okf vision: %d VLM reads failed (described=%d) — the vision model may be "
            "down or misconfigured (OKF_VISION_MODEL)", vlm_failures, described)
    return out
