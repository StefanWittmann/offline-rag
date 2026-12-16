"""okf extract tests.

The Multistrada figure/budget tests below run against `multistrada-slice.pdf` — a small,
locally-built page-slice of the gitignored 462-page OM (see
`agent/scripts/build_multistrada_slice.py`) — instead of the full PDF, cutting them from
~4.5 min to ~16s. A few are still > 5s and carry `@pytest.mark.slow`.

  fast subset:  uv run pytest -m "not slow"
  everything:   uv run pytest
"""

import io

import pytest
from PIL import Image

from offline_rag.okf import extract
from offline_rag.okf.extract import _page_qualifies


# Trimmed 23-page slice of the (gitignored) 462-page Multistrada OM, built locally by
# `agent/scripts/build_multistrada_slice.py`. It replaces the full PDF in the slow okf parse
# tests so they run in seconds instead of ~5.5 min while preserving each test's structural
# intent. Original->slice page map is in that builder's docstring; the dimension "Maße"
# drawings (orig 399/401) land at slice indices 21/22.


# ---------------------------------------------------------------------------
# Scanned-doc detection + scanned-doc figure policy (the re-scope, 2026-06-24)
# ---------------------------------------------------------------------------


def test_scanned_page_qualifies_keeps_text_drops_toc_and_blank():
    # Pure predicate: on a scan, KEEP every page except a TOC/index or a near-blank page. The blank
    # threshold (2) sits just below the smallest real-figure OCR word count (~3) so recall is protected.
    assert extract._scanned_page_qualifies("ein zwei drei", blank_words=2) is True   # 3 words = real-fig floor
    assert extract._scanned_page_qualifies("ein zwei", blank_words=2) is False       # 2 words = blank
    assert extract._scanned_page_qualifies("   ", blank_words=2) is False            # empty
    assert extract._scanned_page_qualifies(
        "INHALTSVERZEICHNIS  Kapitel 1 ......... 4", blank_words=2) is False          # TOC veto


# --- region-aware content gate (pure predicate) ---

_KW = dict(thr_raster_cov=0.10, thr_vector_objs=60, word_limit=120)


def _q(text, *, rmax=0.0, rtot=None, spanning=False, nvec=0):
    return _page_qualifies(text, raster_cov_total=(rtot if rtot is not None else rmax),
                           raster_spanning=spanning, nvec=nvec, **_KW)


def test_standalone_figure_kept_even_when_text_dense():
    # Schlaufe-style: a real BOUNDED raster (rmax 0.12, not page-spanning) on a 166-word
    # procedure page → KEEP (genuine figure region).
    text = " ".join(["wort"] * 166)
    assert _q(text, rmax=0.12, spanning=False) is True


def test_fullpage_diagram_kept_when_sparse_text():
    # A full-page technical drawing: page-spanning raster but almost no text → KEEP.
    assert _q("Abb. 4 Gesamtansicht", rmax=0.9, spanning=True) is True


def test_decoration_on_text_page_rejected():
    # Harley warning/TOC-style: page-spanning DECORATIVE raster on a text-dense page → DROP.
    text = " ".join(["wort"] * 200)
    assert _q(text, rmax=0.9, spanning=True) is False


def test_toc_page_rejected():
    assert extract._looks_like_toc("INHALTSVERZEICHNIS  Kapitel 1 .......... 4") is True
    assert _q("INHALTSVERZEICHNIS  Kapitel 1 .......... 4", rmax=0.9, spanning=True) is False


def test_looks_like_toc_dotleader_threshold():
    # _TOC_DOT_LEADERS = 25: >= 25 dot-leader matches → TOC; < 25 → not a TOC.
    # Each line contributes one match for `\.{4,}`; 26 lines fires the threshold, 10 does not.
    hi = "\n".join(f"Item {i} .......... {i}" for i in range(26))
    lo = "\n".join(f"Item {i} .......... {i}" for i in range(10))
    assert extract._looks_like_toc(hi) is True
    assert extract._looks_like_toc(lo) is False


def test_blank_page_rejected():
    assert _q("  ", rmax=0.0, nvec=0) is False


def test_text_dense_vector_only_table_rejected():
    # A spec TABLE page: text-dense, high vector (grid lines), NO raster → still reject.
    assert _q(" ".join(["wort"] * 200), rmax=0.0, nvec=90) is False


def test_sparse_vector_diagram_kept():
    assert _q("Abb. 3 Maßzeichnung", rmax=0.0, nvec=0) is True   # Abb marker, sparse text
    assert _q("Maßzeichnung", rmax=0.0, nvec=70) is True          # vector signal, sparse text


def test_figure_concepts_word_limit_env_knob(monkeypatch):
    # OKF_FIG_WORD_LIMIT lowers the sparse threshold at call time.
    from offline_rag.okf import vision
    monkeypatch.setenv("OKF_FIG_WORD_LIMIT", "5")
    captured = {}

    def fake_regions(pdf_path, page_texts, **kw):
        captured.update(kw)
        return []

    monkeypatch.setattr(vision.extract, "figure_regions", fake_regions)
    vision.figure_concepts("ignored.pdf", ["a b c"], image_dir=None)
    assert captured["word_limit"] == 5


from offline_rag.okf import vision


def test_figure_concepts_reports_on_progress(monkeypatch):
    # on_progress(k, n) fires once per region, k monotonic 1..N, n stable.
    monkeypatch.setattr(vision.extract, "figure_regions", lambda *a, **k: [
        vision.extract.FigureRegion(0, None, None),
        vision.extract.FigureRegion(1, None, None),
        vision.extract.FigureRegion(2, None, None),
    ])
    monkeypatch.setattr(vision, "render_page_png", lambda pdf, i, dpi=160: f"PNG{i}".encode())
    monkeypatch.setattr(vision.extract, "_image_ahash", lambda png: hash(png) & 0xFFFF)  # distinct
    n = {"i": 0}
    monkeypatch.setattr(vision, "describe_page",
                        lambda png: f"Breite {n.__setitem__('i', n['i'] + 1) or n['i']} mm")
    seen: list[tuple[int, int]] = []
    vision.figure_concepts("ignored.pdf", ["a", "b", "c"], image_dir=None,
                           on_progress=lambda k, total: seen.append((k, total)))
    assert seen == [(1, 3), (2, 3), (3, 3)]


# ---------------------------------------------------------------------------
# Env-helper unit tests
# ---------------------------------------------------------------------------

def test_env_int_returns_default_when_unset(monkeypatch):
    monkeypatch.delenv("OKF_TEST_INT_VAR", raising=False)
    assert vision._env_int("OKF_TEST_INT_VAR", 42) == 42


def test_env_int_returns_parsed_value_when_set(monkeypatch):
    monkeypatch.setenv("OKF_TEST_INT_VAR", "99")
    assert vision._env_int("OKF_TEST_INT_VAR", 42) == 99


def test_env_float_returns_default_when_unset(monkeypatch):
    monkeypatch.delenv("OKF_TEST_FLOAT_VAR", raising=False)
    assert vision._env_float("OKF_TEST_FLOAT_VAR", 0.10) == pytest.approx(0.10)


def test_env_float_returns_parsed_value_when_set(monkeypatch):
    monkeypatch.setenv("OKF_TEST_FLOAT_VAR", "0.25")
    assert vision._env_float("OKF_TEST_FLOAT_VAR", 0.10) == pytest.approx(0.25)


def test_env_int_returns_default_on_invalid_value(monkeypatch):
    monkeypatch.setenv("OKF_TEST_INT_VAR", "notanumber")
    assert vision._env_int("OKF_TEST_INT_VAR", 7) == 7


# ---------------------------------------------------------------------------
# Env-override behavior test
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# detect_regions + _merge_boxes (pure clustering core — Task 1)
# ---------------------------------------------------------------------------

def test_merge_boxes_joins_near_and_keeps_far():
    boxes = [(0, 0, 10, 10), (11, 0, 20, 10), (200, 200, 210, 210)]
    merged = extract._merge_boxes(boxes, gap=2)        # 11-10=1 <= gap → first two join
    assert (0, 0, 20, 10) in merged
    assert (200, 200, 210, 210) in merged
    assert len(merged) == 2


def test_detect_regions_drops_page_border_so_no_bridge():
    # a full-width border rule must NOT bridge two separate figures into one region
    boxes = [
        (0, 0, 600, 2),            # top border (spans width) -> dropped
        (50, 50, 250, 200),        # figure A
        (350, 500, 550, 700),      # figure B (far from A)
    ]
    regions = extract.detect_regions(boxes, 600, 800, gap_frac=0.02)
    assert len(regions) == 2


def test_detect_regions_filters_specks_and_pads_and_clamps():
    # big region must stay UNDER the 85% border-span filter (0.85*600=510w, 0.85*800=680h)
    boxes = [(10, 10, 12, 12),                         # speck -> below min area
             (40, 40, 500, 700)]                       # big region (460w x 660h)
    regions = extract.detect_regions(boxes, 600, 800, gap_frac=0.02, pad_frac=0.01)
    assert len(regions) == 1
    x0, top, x1, bottom = regions[0]
    assert x0 >= 0 and top >= 0 and x1 <= 600 and bottom <= 800   # clamped
    assert x0 < 40 and x1 > 500                                   # padded outward


def test_detect_regions_caps_count_and_empty_input():
    assert extract.detect_regions([], 600, 800) == []
    # 8 tall separate cols, each 100w (>= 10% of 900) and spaced 10pt apart (no merge at gap 0).
    # Height 500 stays UNDER the border-span filter (0.85*800=680) so they aren't dropped.
    boxes = [(i * 110, 0, i * 110 + 100, 500) for i in range(8)]
    regions = extract.detect_regions(boxes, 900, 800, gap_frac=0.0, max_regions=3)
    assert len(regions) == 3


def test_detect_regions_drops_wide_short_banner():
    # a chapter-header banner is wide (>30% page w) AND short (<9% page h) -> dropped;
    # a same-width but tall figure is kept.
    page_w, page_h = 600, 800
    banner = (40, 20, 280, 70)       # 240w (40%) x 50h (6%)  -> banner -> dropped
    figure = (40, 120, 280, 700)     # 240w (40%) x 580h (72%) -> kept
    regions = extract.detect_regions([banner, figure], page_w, page_h, gap_frac=0.0)
    assert len(regions) == 1
    assert regions[0][1] > 100       # kept region's top is the figure's (~120), not the banner's (~20)


def test_detect_regions_banner_filter_tunable_off():
    page_w, page_h = 600, 800
    banner = (40, 20, 280, 70)
    figure = (40, 120, 280, 700)
    regions = extract.detect_regions([banner, figure], page_w, page_h, gap_frac=0.0, band_max_h_frac=0.0)
    assert len(regions) == 2         # band filter disabled (height < 0 never true) -> banner kept


# ---------------------------------------------------------------------------
# nearest_caption (pure caption-matching helper — Task 2)
# ---------------------------------------------------------------------------

def _w(text, x0, x1, top, bottom):
    return {"text": text, "x0": x0, "x1": x1, "top": top, "bottom": bottom}


def test_nearest_caption_joins_split_abb_and_number():
    words = [_w("Abb.", 100, 130, 510, 520), _w("196", 132, 150, 510, 520),
             _w("Text", 0, 40, 10, 20)]
    bbox = (90, 50, 300, 500)                          # region just above the caption
    assert extract.nearest_caption(words, bbox) == "Abb. 196"


def test_nearest_caption_none_when_absent_or_no_bbox():
    words = [_w("Hallo", 0, 50, 10, 20)]
    assert extract.nearest_caption(words, (0, 0, 100, 100)) is None
    assert extract.nearest_caption(words, None) is None


def test_nearest_caption_ignores_caption_outside_x_range():
    words = [_w("Abb.5", 500, 540, 510, 520)]          # far to the right of the region
    assert extract.nearest_caption(words, (0, 0, 100, 500)) is None


# ---------------------------------------------------------------------------
# figure_regions (pdfplumber wrapper — Task 3)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# crop_page_png (Task 4)
# ---------------------------------------------------------------------------

def _png(w, h):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def test_crop_page_png_crops_to_scaled_bbox():
    full = _png(600, 800)                               # at dpi=72 → 1:1 with points
    out = extract.crop_page_png(full, (100, 100, 300, 500), dpi=72)
    assert Image.open(io.BytesIO(out)).size == (200, 400)


def test_crop_page_png_none_returns_full_bytes():
    full = _png(600, 800)
    assert extract.crop_page_png(full, None) == full


def test_crop_page_png_degenerate_returns_full():
    full = _png(600, 800)
    assert extract.crop_page_png(full, (10, 10, 10, 10), dpi=72) == full


# ---------------------------------------------------------------------------
# figure_concepts — per-region emission (Task 5)
# ---------------------------------------------------------------------------

def test_figure_concepts_emits_one_concept_per_region(monkeypatch, tmp_path):
    from offline_rag.okf import vision
    monkeypatch.setattr(vision.extract, "figure_regions", lambda *a, **k: [
        vision.extract.FigureRegion(3, (10, 10, 100, 100), "Abb. 5"),
        vision.extract.FigureRegion(3, (10, 200, 100, 300), None),
    ])
    renders = {"n": 0}

    def fake_render(pdf, i, dpi=160):
        renders["n"] += 1
        return _png(600, 800)

    monkeypatch.setattr(vision, "render_page_png", fake_render)
    # Deterministic, far-apart ahashes (Hamming distance 16 >> threshold 6) so the two distinct
    # region crops are never collapsed. NB hash(bytes) is per-process randomized (PYTHONHASHSEED),
    # which would intermittently put two crops within the dedup threshold — hence the fixed values.
    _ah = iter([0x0000, 0xFFFF])
    monkeypatch.setattr(vision.extract, "_image_ahash", lambda png: next(_ah))
    seen = {"n": 0}
    monkeypatch.setattr(vision, "describe_page",
                        lambda png: f"Breite {seen.__setitem__('n', seen['n'] + 1) or seen['n']} mm")
    progress = []
    figs = vision.figure_concepts("ignored.pdf", ["", "", "", "p3"], image_dir=tmp_path / "img",
                                  image_url_prefix="d/images",
                                  on_progress=lambda k, n: progress.append((k, n)))
    assert [c.path for c in figs] == ["figures/page-0003-00.md", "figures/page-0003-01.md"]
    assert figs[0].title == "Abb. 5"                       # caption wins the title
    assert figs[0].extra == {"page": 3, "region": 0}
    assert renders["n"] == 1                               # page 3 rendered ONCE across 2 regions
    assert progress == [(1, 2), (2, 2)]                    # on_progress per region (item 7)
    assert (tmp_path / "img" / "page-0003-00.png").exists()


def test_figure_concepts_dedups_visual_duplicate_regions(monkeypatch, tmp_path):
    from offline_rag.okf import vision
    monkeypatch.setattr(vision.extract, "figure_regions", lambda *a, **k: [
        vision.extract.FigureRegion(1, (0, 0, 50, 50), None),
        vision.extract.FigureRegion(2, (0, 0, 50, 50), None),
    ])
    monkeypatch.setattr(vision, "render_page_png", lambda pdf, i, dpi=160: _png(600, 800))
    monkeypatch.setattr(vision.extract, "crop_page_png", lambda png, bbox, dpi=160: b"SAMECROP")
    monkeypatch.setattr(vision.extract, "_image_ahash", lambda png: 42)   # identical hash
    monkeypatch.setattr(vision, "describe_page", lambda png: "x mm")
    figs = vision.figure_concepts("ignored.pdf", ["", "", ""], image_dir=None)
    assert len(figs) == 1                                  # second region deduped by ahash


# ---------------------------------------------------------------------------
# Fix 1 — per-page guard in figure_regions (reviewer fix)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Fix 2 — single-slot page render cache in figure_concepts (reviewer fix)
# ---------------------------------------------------------------------------

def test_figure_concepts_single_slot_page_cache(monkeypatch):
    """Regions on pages [3, 3, 5]: page 3 is rendered exactly ONCE (not twice), page 5
    once — 2 renders total.  3 distinct concepts with the correct paths are emitted."""
    from offline_rag.okf import vision
    monkeypatch.setattr(vision.extract, "figure_regions", lambda *a, **k: [
        vision.extract.FigureRegion(3, None, None),
        vision.extract.FigureRegion(3, None, None),
        vision.extract.FigureRegion(5, None, None),
    ])
    renders = {"n": 0}

    def counting_render(pdf, i, dpi=160):
        renders["n"] += 1
        return _png(600, 800)

    monkeypatch.setattr(vision, "render_page_png", counting_render)
    # Far-apart ahashes so none of the three crops are deduped (Hamming distance >> 6).
    _ah = iter([0x0000, 0xFFFF, 0x0F0F])
    monkeypatch.setattr(vision.extract, "_image_ahash", lambda png: next(_ah))
    desc_n = {"n": 0}
    _descs = ["Breite 1 mm", "Höhe 2 mm", "Länge 3 mm"]

    def distinct_describe(png):
        v = desc_n["n"]
        desc_n["n"] += 1
        return _descs[v]

    monkeypatch.setattr(vision, "describe_page", distinct_describe)
    figs = vision.figure_concepts("ignored.pdf", [""] * 6, image_dir=None)
    assert renders["n"] == 2, f"expected 2 renders (page 3 once + page 5 once), got {renders['n']}"
    assert [c.path for c in figs] == [
        "figures/page-0003-00.md",
        "figures/page-0003-01.md",
        "figures/page-0005-00.md",
    ]


# ---------------------------------------------------------------------------
# resolve_figure_thresholds — single source of truth for OKF_FIG_* env knobs
# ---------------------------------------------------------------------------

def test_resolve_figure_thresholds_defaults_when_env_unset(monkeypatch):
    monkeypatch.delenv("OKF_FIG_RASTER_COV", raising=False)
    monkeypatch.delenv("OKF_FIG_VECTOR_OBJS", raising=False)
    monkeypatch.delenv("OKF_FIG_WORD_LIMIT", raising=False)
    rc, vo, wl = extract.resolve_figure_thresholds(word_limit=120)
    assert rc == pytest.approx(0.10)
    assert vo == 60
    assert wl == 120


def test_resolve_figure_thresholds_returns_env_raster_cov(monkeypatch):
    monkeypatch.setenv("OKF_FIG_RASTER_COV", "0.05")
    monkeypatch.delenv("OKF_FIG_VECTOR_OBJS", raising=False)
    monkeypatch.delenv("OKF_FIG_WORD_LIMIT", raising=False)
    rc, vo, wl = extract.resolve_figure_thresholds()
    assert rc == pytest.approx(0.05)
    assert vo == 60     # unchanged
    assert wl == 120    # unchanged


def test_resolve_figure_thresholds_returns_env_vector_objs(monkeypatch):
    monkeypatch.delenv("OKF_FIG_RASTER_COV", raising=False)
    monkeypatch.setenv("OKF_FIG_VECTOR_OBJS", "30")
    monkeypatch.delenv("OKF_FIG_WORD_LIMIT", raising=False)
    rc, vo, wl = extract.resolve_figure_thresholds()
    assert rc == pytest.approx(0.10)
    assert vo == 30
    assert wl == 120


def test_resolve_figure_thresholds_word_limit_env_overrides_arg(monkeypatch):
    monkeypatch.delenv("OKF_FIG_RASTER_COV", raising=False)
    monkeypatch.delenv("OKF_FIG_VECTOR_OBJS", raising=False)
    monkeypatch.setenv("OKF_FIG_WORD_LIMIT", "80")
    rc, vo, wl = extract.resolve_figure_thresholds(word_limit=200)
    assert wl == 80     # env beats the arg


# --- table-VLM routing: a scanned multi-column spec table must go to transcribe_table, not
#     describe_page (which loses the model->row labels — the FXSTDI 2413/961-vs-2423/912 bug). ---
def test_looks_like_table_flags_table_caption():
    from offline_rag.okf.vision import _looks_like_table
    # the real (garbled) scanned dims-page OCR: a "Tabelle" caption + model codes + many digits
    txt = ("ABMESSUNGEN Tabelle 1. Modellabmessungen FXSTD/1 FXSTB/1 "
           "Radstand 1699 Laenge 2413 2423 Breite 961 912 Hoehe 1178")
    assert _looks_like_table(txt) is True


def test_looks_like_table_flags_digit_dense_page_without_caption():
    from offline_rag.okf.vision import _looks_like_table
    assert _looks_like_table("Radstand 1699 Laenge 2413 Breite 961 Hoehe 1178 Sattel 662 " * 4) is True


def test_looks_like_table_skips_prose_figure_caption():
    from offline_rag.okf.vision import _looks_like_table
    assert _looks_like_table(
        "Abbildung 5 zeigt den Lenker mit den Bedienelementen auf der linken Seite des Motorrads.") is False


# ---------------------------------------------------------------------------
# nearest_caption_line + _extend_bbox_to_caption (Task 3 — caption crop)
# ---------------------------------------------------------------------------

def _caption_words_fixture():
    # A figure region (the bike drawing) spanning y 40..200, and a caption line BELOW it at y~210.
    return [
        {"text": "Abbildung", "x0": 50, "x1": 110, "top": 205, "bottom": 218},
        {"text": "8.",        "x0": 112, "x1": 128, "top": 205, "bottom": 218},
        {"text": "Softail",   "x0": 130, "x1": 180, "top": 205, "bottom": 218},
        {"text": "Deuce",     "x0": 182, "x1": 224, "top": 205, "bottom": 218},
        {"text": "(FXSTD/I)", "x0": 226, "x1": 300, "top": 205, "bottom": 218},
        {"text": "Linke",     "x0": 302, "x1": 340, "top": 205, "bottom": 218},
        {"text": "Seitenansicht", "x0": 342, "x1": 430, "top": 205, "bottom": 218},
    ]


def test_nearest_caption_line_returns_full_line_and_bbox():
    words = _caption_words_fixture()
    bbox = (40, 40, 440, 200)               # the figure region above the caption
    res = extract.nearest_caption_line(words, bbox)
    assert res is not None
    text, cbox = res
    assert "Softail Deuce (FXSTD/I)" in text and "Seitenansicht" in text
    assert cbox[3] > 200                      # caption bottom is below the region bottom


def test_nearest_caption_line_none_when_no_caption():
    words = [{"text": "Drehmoment", "x0": 50, "x1": 120, "top": 205, "bottom": 218}]
    assert extract.nearest_caption_line(words, (40, 40, 440, 200)) is None


def test_extend_bbox_to_caption_extends_bottom_bounded():
    bbox = (40, 40, 440, 200)
    cbox = (50, 205, 430, 218)
    out = extract._extend_bbox_to_caption(bbox, cbox, page_h=800, max_band_frac=0.06)
    assert out[0] == 40 and out[1] == 40      # left/top unchanged
    assert out[3] == 218                       # bottom extended to the caption (218 < 200+48 cap)


def test_extend_bbox_to_caption_respects_band_cap():
    bbox = (40, 40, 440, 200)
    cbox = (50, 700, 430, 720)                # caption far below → clamp to the band
    out = extract._extend_bbox_to_caption(bbox, cbox, page_h=800, max_band_frac=0.06)
    assert out[3] == 200 + 0.06 * 800          # 248, not 720


def test_extend_bbox_to_caption_noop_when_caption_inside():
    bbox = (40, 40, 440, 300)
    cbox = (50, 205, 430, 218)                 # already inside
    assert extract._extend_bbox_to_caption(bbox, cbox, page_h=800)[3] == 300


def test_nearest_caption_line_excludes_other_column():
    # Figure region in the LEFT half of the page; a stray right-column word at the same y
    # as the caption must be excluded (caption belongs to the figure above it, same column).
    left_bbox = (40, 40, 240, 200)              # left-column figure region
    cap_words = [
        {"text": "Abbildung",    "x0":  50, "x1": 110, "top": 205, "bottom": 218},
        {"text": "8.",           "x0": 112, "x1": 128, "top": 205, "bottom": 218},
        {"text": "Linke",        "x0": 130, "x1": 175, "top": 205, "bottom": 218},
        {"text": "Seitenansicht","x0": 177, "x1": 280, "top": 205, "bottom": 218},
    ]
    stray = {"text": "Tabelle", "x0": 320, "x1": 380, "top": 205, "bottom": 218}
    words = cap_words + [stray]

    res = extract.nearest_caption_line(words, left_bbox)
    assert res is not None, "caption must be found"
    text, cbox = res
    assert "Tabelle" not in text, "stray right-column word must be excluded from caption text"
    assert cbox[2] < 300, "caption bbox x1 must stay within the left column (< 300)"


def test_nearest_caption_line_returns_full_line_single_column():
    # Single-column page: full-width region (rx0=40, rx1=440); caption spans 50..430.
    # The column-bounding filter must NOT clip any caption word (margin = 0.25*400+6 = 106).
    words = _caption_words_fixture()            # reuse existing fixture
    bbox = (40, 40, 440, 200)
    res = extract.nearest_caption_line(words, bbox)
    assert res is not None
    text, cbox = res
    # All seven words must survive the column filter (region is full-width, margin=106)
    assert "Softail Deuce (FXSTD/I)" in text and "Seitenansicht" in text


# ---------------------------------------------------------------------------
# Image-only regime: photos / no-OCR scans (no text layer) — 2026-06-27
# ---------------------------------------------------------------------------

from offline_rag.okf import photos as _photos  # noqa: E402


def _photo_pdf(n=2):
    import io
    from PIL import Image
    pages = []
    for i in range(n):
        buf = io.BytesIO()
        Image.new("RGB", (600, 800), (40 + i * 30, 90, 160)).save(buf, format="PNG")
        pages.append(buf.getvalue())
    return _photos.assemble_pdf(pages)


def test_is_image_only_pdf_true_for_photo_pdf(tmp_path):
    p = tmp_path / "photos.pdf"
    p.write_bytes(_photo_pdf(2))
    texts = extract.extract_page_texts(str(p))
    assert extract.is_scanned_pdf(str(p)) is True       # full-page rasters
    assert extract.is_image_only_pdf(str(p), texts) is True


def test_is_image_only_pdf_false_when_text_present(tmp_path):
    p = tmp_path / "photos.pdf"
    p.write_bytes(_photo_pdf(2))
    texts = ["lots of real ocr words here " * 5, "more text on page two " * 5]
    assert extract.is_image_only_pdf(str(p), texts) is False   # has a text layer → not image-only


def test_image_only_max_words_env_knob(monkeypatch):
    monkeypatch.setenv("OKF_IMAGE_ONLY_MAX_WORDS", "3")
    assert extract._image_only_max_words() == 3
    monkeypatch.delenv("OKF_IMAGE_ONLY_MAX_WORDS", raising=False)
    assert extract._image_only_max_words() == 8


def test_page_is_figure_image_only_keeps_text_less_page():
    # The make-or-break case: a text-less page (0 words) is dropped on the SCANNED path (blank veto)
    # but KEPT on the image-only path (the VLM provides the content).
    assert extract._page_is_figure(None, "", scanned=True, image_only=False, blank_words=2,
                                   raster_cov=0.10, vector_objs=60, word_limit=120) is False
    assert extract._page_is_figure(None, "", scanned=True, image_only=True, blank_words=2,
                                   raster_cov=0.10, vector_objs=60, word_limit=120) is True


def test_figure_page_indices_keeps_all_photo_pages(tmp_path):
    # End-to-end gate on a real assembled photo PDF: every page is selected (none vetoed as blank),
    # so the VLM pass runs on all of them — the zero-concept-ingest bug is fixed.
    p = tmp_path / "photos.pdf"
    p.write_bytes(_photo_pdf(3))
    texts = extract.extract_page_texts(str(p))
    idx = extract.figure_page_indices(str(p), texts)
    assert idx == [0, 1, 2]


def test_figure_regions_keeps_all_photo_pages(tmp_path):
    # Sister of the figure_page_indices test: figure_regions drives the actual VLM crop selection
    # in the build, so it must ALSO keep every photo page (image-only regime, no blank veto).
    p = tmp_path / "photos.pdf"
    p.write_bytes(_photo_pdf(3))
    texts = extract.extract_page_texts(str(p))
    regions = extract.figure_regions(str(p), texts)
    pages = {r.page_index for r in regions}
    assert pages == {0, 1, 2}
