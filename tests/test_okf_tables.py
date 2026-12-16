# agent/tests/test_okf_tables.py
#
# The Multistrada dimension test runs against `multistrada-slice.pdf` (a small, locally-built
# page-slice of the gitignored 462-page OM — see agent/scripts/build_multistrada_slice.py),
# not the full PDF, cutting it from ~113s to ~8s. It is still > 5s so it carries
# @pytest.mark.slow. Fast subset: `uv run pytest -m "not slow"`; everything: `uv run pytest`.


from offline_rag.okf import tables as t
from offline_rag.okf import vision as _vision


def test_alnum_ratio_clean_vs_garbage():
    assert t.alnum_ratio("Gesamtlänge 2413") > 0.9
    assert t.alnum_ratio("·+·~:'/") < 0.6
    assert t.alnum_ratio("") == 0.0
    assert t.alnum_ratio(None) == 0.0


def test_header_is_readable_clean_header_true():
    rows = [["Modell", "Länge", "Breite"], ["A", "2413", "961"]]
    assert t.header_is_readable(rows) is True


def test_header_is_readable_garbage_header_false():
    rows = [["i=xsr~:r'T", "·+·FXSTD/1'", "❖ ~ :"], ["Gesamtlänge", "2413", "961"]]
    assert t.header_is_readable(rows) is False


def test_header_is_readable_skips_empty_leading_row():
    rows = [[None, None], ["Modell", "Wert"]]
    assert t.header_is_readable(rows) is True


def test_render_markdown_one_line_per_row_and_greppable():
    rows = [["Maß", "mm"], ["Gesamtlänge", "2413,00"], ["Gesamtbreite", "961,90"]]
    md = t.render_markdown(rows)
    lines = md.splitlines()
    # every data row is exactly one line carrying label + value
    laenge = [l for l in lines if "Gesamtlänge" in l]
    assert len(laenge) == 1 and "2413,00" in laenge[0]


def test_render_markdown_repairs_split_digit():
    rows = [["Gesamtlänge", "2423,1 6"]]
    assert "2423,16" in t.render_markdown(rows)


def test_render_markdown_drops_full_garbage_row():
    rows = [["❖ ~ :", "'[ \"\""], ["Radstand", "1699"]]
    md = t.render_markdown(rows)
    assert "Radstand" in md
    assert "❖ ~ :" not in md


def test_caption_title_prefers_tabelle_caption():
    assert t.caption_title("Tabelle 1. Modellabmessungen", "fallback") == "Tabelle 1. Modellabmessungen"


def test_caption_title_falls_back_on_noise_caption():
    assert t.caption_title("schalten.", "Seite 24") == "Seite 24"


def test_slug_is_kebab_and_bounded():
    s = t._slug("Tabelle 1. Modellabmessungen / V4S")
    assert s == "tabelle-1-modellabmessungen-v4s"
    assert len(t._slug("x" * 200)) <= 60


def test_reconcile_high_confidence_keeps_values_and_adds_vision_header():
    pdf_rows = [["Gesamtlänge", "2413,00", "2423,16"], ["Gesamtbreite", "961,90", "912,00"]]
    vlm = "| Maß | FXSTD/I | FLSTC/I |\n| Gesamtlänge | 2413,00 | 2423,16 |\n| Gesamtbreite | 961,90 | 912,00 |"
    body, conf = t.reconcile(pdf_rows, vlm)
    assert conf > 0.9
    assert "FXSTD/I" in body                  # vision-read model code is greppable
    assert "2413,00" in body                  # authoritative pdfplumber value retained
    assert "Hinweis" not in body              # high confidence → no caveat


def test_reconcile_low_confidence_adds_caveat():
    pdf_rows = [["Gesamtlänge", "2413,00"], ["Gesamtbreite", "961,90"]]
    vlm = "| Maß | FXSTD/I |\n| Gesamtlänge | 9999 |\n| Gesamtbreite | 8888 |"   # numbers disagree
    body, conf = t.reconcile(pdf_rows, vlm)
    assert conf < 0.5
    assert "Hinweis" in body
    assert "2413,00" in body                  # still trusts pdfplumber values


def test_reconcile_no_numbers_zero_confidence():
    body, conf = t.reconcile([["a", "b"]], "| x | y |")
    assert conf == 0.0


def test_strip_table_artifacts_removes_latex():
    raw = "| TEIL | FXST$\\small\\text{/A}$ | FXSTD$\\small\\text{/I}$ |"
    out = _vision._strip_table_artifacts(raw)
    assert "\\small" not in out and "\\text" not in out and "$" not in out
    assert "FXST/A" in out and "FXSTD/I" in out


def test_transcribe_table_strips_and_returns(monkeypatch):
    monkeypatch.setattr(_vision, "omlx_message", lambda msg, **kw: "| a | b$\\text{X}$ |")
    out = _vision.transcribe_table(b"\x89PNG\r\n\x1a\n")
    assert "$" not in out and "bX" in out


def test_table_concepts_tier1_makes_no_vision_call(monkeypatch):
    # Clean-header table → Tier 1, transcribe MUST NOT be called.
    calls = {"n": 0}

    def boom(png):
        calls["n"] += 1
        return "x"

    monkeypatch.setattr(t, "detect_tables", lambda *a, **k: [
        t.DetectedTable(5, [["Modell", "Wert"], ["A", "1"], ["B", "2"]], (0, 0, 1, 1),
                        "Tabelle 1. Test"),
    ])
    out = t.table_concepts("ignored.pdf", transcribe=boom)
    assert len(out) == 1
    assert out[0].type == "table"
    assert out[0].path == "tables/p0005-00-tabelle-1-test.md"
    assert out[0].extra == {"page": 5, "tier": 1, "confidence": None}
    assert out[0].title == "Tabelle 1. Test"
    assert "Modell" in out[0].body
    assert calls["n"] == 0


def test_table_concepts_tier2_escalates_to_vision(monkeypatch):
    monkeypatch.setattr(t, "detect_tables", lambda *a, **k: [
        t.DetectedTable(7, [["i=xsr~:r'T", "❖~:"], ["Gesamtlänge", "2413,00"]], (0, 0, 1, 1),
                        "Tabelle 1. Abmessungen"),
    ])
    monkeypatch.setattr(t, "render_page_png", lambda *a, **k: b"PNG")
    out = t.table_concepts("ignored.pdf",
                           transcribe=lambda png: "| Maß | FXSTD/I |\n| Gesamtlänge | 2413,00 |")
    assert len(out) == 1
    assert out[0].extra["tier"] == 2
    assert "FXSTD/I" in out[0].body
    assert "2413,00" in out[0].body


def test_table_concepts_reports_on_progress(monkeypatch):
    # on_progress(k, n) fires once per detected table, k monotonic 1..N, n stable.
    monkeypatch.setattr(t, "detect_tables", lambda *a, **k: [
        t.DetectedTable(i, [["Modell", "Wert"], ["A", str(i)]], (0, 0, 1, 1), f"t{i}")
        for i in range(3)
    ])
    seen: list[tuple[int, int]] = []
    t.table_concepts("ignored.pdf", on_progress=lambda k, n: seen.append((k, n)))
    assert seen == [(1, 3), (2, 3), (3, 3)]


def test_table_concepts_excludes_figure_pages(monkeypatch):
    monkeypatch.setattr(t, "detect_tables", lambda *a, **k: [
        t.DetectedTable(399, [["a", "b"], ["c", "d"], ["e", "f"]], (0, 0, 1, 1), "x"),
    ])
    out = t.table_concepts("ignored.pdf", exclude_pages={399})
    assert out == []


def test_table_concepts_vlm_disabled_stays_tier1(monkeypatch):
    monkeypatch.setattr(t, "detect_tables", lambda *a, **k: [
        t.DetectedTable(7, [["i=xsr~:r'T", "❖~:"], ["Gesamtlänge", "2413,00"]], (0, 0, 1, 1), "x"),
    ])
    called = {"n": 0}
    out = t.table_concepts("ignored.pdf", vlm_enabled=False,
                           transcribe=lambda png: called.__setitem__("n", called["n"] + 1) or "x")
    assert len(out) == 1 and out[0].extra["tier"] == 1 and called["n"] == 0


def test_table_concepts_max_vlm_budget(monkeypatch):
    # DISTINCT values per table so the value-signature dedup does not collapse them.
    def garbage_rows(i):
        return [["i=xsr~:r'T", "❖~:"], ["Gesamtlänge", f"{2413 + i},00"]]

    monkeypatch.setattr(t, "detect_tables", lambda *a, **k: [
        t.DetectedTable(i, garbage_rows(i), (0, 0, 1, 1), f"t{i}") for i in range(5)
    ])
    monkeypatch.setattr(t, "render_page_png", lambda *a, **k: b"PNG")
    calls = {"n": 0}

    def fake(png):
        calls["n"] += 1
        return f"| M | V |\n| Gesamtlänge | {calls['n']} |"

    out = t.table_concepts("ignored.pdf", max_vlm=2, transcribe=fake)
    assert calls["n"] <= 2                        # budget honored
    assert len(out) == 5                          # the rest fall back to Tier-1


from offline_rag.okf import workspace as ws
from offline_rag.okf.okf import Concept, load_bundle

# Trimmed 23-page slice of the (gitignored) 462-page Multistrada OM, built locally by
# `agent/scripts/build_multistrada_slice.py`. The Maße dimension drawings (orig 399/401) land
# at slice indices 21/22. See that builder's docstring for the full original->slice page map.


def test_build_doc_wires_tables_into_bundle(monkeypatch, tmp_path):
    # Offline WIRING test: stub the heavy halves (text-build, figures) so we verify ONLY that
    # build_doc_into_workspace runs the table pass on ALL detected tables and writes them to the
    # bundle. Figure pages are deliberately NOT excluded anymore: figure_concepts is time-budgeted
    # (best-effort), so excluding its pages made deterministic table concepts flap with figure
    # timing (the 27-30/30 eval incident). No PDF parsing, no oMLX.
    monkeypatch.setattr("offline_rag.okf.extract.extract_page_texts", lambda p: ["p0", "p1"])
    monkeypatch.setattr("offline_rag.okf.build_hybrid.build", lambda md, product: [
        Concept(type="product", path=f"product/{product}.md", title=product, body="x")])
    monkeypatch.setattr("offline_rag.okf.vision.figure_concepts", lambda *a, **k: [
        Concept(type="figure", path="figures/page-0007.md", title="f", body="b", extra={"page": 7})])
    # Task-8 signature gate: figure_page_indices (pdfplumber) now runs BEFORE figure_concepts; on
    # the fake PDF bytes it would raise, so stub it NON-empty → gate opens → the stubbed figure pass
    # runs and emits the page-7 figure that the table pass must exclude.
    monkeypatch.setattr("offline_rag.okf.extract.figure_page_indices", lambda *a, **k: [7])
    captured = {}

    def fake_tc(pdf_path, *, exclude_pages=frozenset(), **kw):
        captured["exclude"] = set(exclude_pages)
        return [Concept(type="table", path="tables/p0003-x.md", title="T", body="| a | 1 |",
                        extra={"page": 3, "tier": 1, "confidence": None})]

    monkeypatch.setattr("offline_rag.okf.tables.table_concepts", fake_tc)
    ws.build_doc_into_workspace("doc", b"%PDF-1.4", tmp_path)
    concepts = load_bundle(tmp_path / "doc")
    assert any(c.type == "table" for c in concepts)     # table concept landed in the bundle
    assert captured["exclude"] == set()                  # figure pages no longer excluded


def test_table_concepts_never_raises_on_transcribe_error(monkeypatch):
    # A transcription failure on an unreadable-header table must NOT propagate; the table
    # degrades to its Tier-1 markdown body and ingest continues.
    monkeypatch.setattr(t, "detect_tables", lambda *a, **k: [
        t.DetectedTable(7, [["i=xsr~:r'T", "❖~:"], ["Gesamtlänge", "2413,00"]], (0, 0, 1, 1), "x"),
    ])
    monkeypatch.setattr(t, "render_page_png", lambda *a, **k: b"PNG")

    def boom(png):
        raise RuntimeError("vision down")

    out = t.table_concepts("ignored.pdf", transcribe=boom)   # must not raise
    assert len(out) == 1
    assert out[0].extra["tier"] == 1                          # fell back to Tier-1
    assert "2413,00" in out[0].body                           # pdfplumber value preserved


def test_table_concepts_same_page_tables_get_distinct_paths(monkeypatch):
    # Two caption-less tables on the SAME page must not collide on path (silent overwrite).
    monkeypatch.setattr(t, "detect_tables", lambda *a, **k: [
        t.DetectedTable(3, [["Modell", "Wert"], ["A", "1"], ["B", "2"]], (0, 0, 1, 1), ""),
        t.DetectedTable(3, [["Modell", "Wert"], ["C", "3"], ["D", "4"]], (0, 0, 1, 1), ""),
    ])
    out = t.table_concepts("ignored.pdf")
    assert len(out) == 2
    assert len({c.path for c in out}) == 2          # distinct paths, no overwrite


def test_table_concepts_never_raises_on_detect_error(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("pdf broken")
    monkeypatch.setattr(t, "detect_tables", boom)
    assert t.table_concepts("ignored.pdf") == []    # must not raise, returns empty


# ─── unpivot_matrix: value-pair shape (the Harley Modellabmessungen incident) ────────────────
HARLEY_HEADERS = ["TEIL", "FXST/I", "FXSTD/I", "FXSTB/I", "FXSTS/I"]
HARLEY_ROWS = [
    ["", "in.", "mm", "in.", "mm", "in.", "mm", "in.", "mm"],
    ["Radstand", "66,90", "1699,26", "66,60", "1691,64", "66,90", "1699,26", "65,40", "1661,16"],
    ["Gesamtlänge", "95,00", "2413,00", "95,40", "2423,16", "95,00", "2413,00", "93,50", "2374,90"],
    ["Sattelhöhe", "26,10", "662,94", "26,00", "660,40", "25,20", "640,08", "25,80", "655,32"],
    # the glued SECOND model block starts with another units-ish row -> must terminate the unpivot
    ["", "in.", "mm", "in. mm", "", "in. mm", "", "", ""],
    ["Gesamtlänge", "94,50", "2400,30", "94,10", "2390,14", "94,30", "2395,22", "", ""],
]


def test_unpivot_value_pairs_attributes_columns_to_models():
    out = t.unpivot_matrix(HARLEY_HEADERS, HARLEY_ROWS)
    assert "### FXSTD/I" in out
    assert "- Gesamtlänge: 95,40 in. / 2423,16 mm" in out
    assert "- Sattelhöhe: 26,00 in. / 660,40 mm" in out
    assert "### FXSTS/I" in out and "- Gesamtlänge: 93,50 in. / 2374,90 mm" in out


def test_unpivot_stops_at_glued_second_block():
    out = t.unpivot_matrix(HARLEY_HEADERS, HARLEY_ROWS)
    # the second block's numbers must NOT be attributed to any model
    assert "2400,30" not in out and "2390,14" not in out


def test_unpivot_returns_empty_on_column_mismatch():
    rows = [["", "in.", "mm"], ["Radstand", "66,90", "1699,26"]]   # 1 pair but 4 models
    assert t.unpivot_matrix(HARLEY_HEADERS, rows) == ""


def test_unpivot_returns_empty_without_units_row():
    rows = [["Radstand", "66,90", "1699,26", "66,60", "1691,64",
             "66,90", "1699,26", "65,40", "1661,16"]]
    assert t.unpivot_matrix(HARLEY_HEADERS, rows) == ""


def test_unpivot_returns_empty_for_too_few_models():
    assert t.unpivot_matrix(["TEIL", "NUR-EINS"], HARLEY_ROWS) == ""


# ─── unpivot_matrix: marker shape (the OM Serviceplan dot matrix) ────────────────────────────
SERVICE_HEADERS = ["nach 1.000 km", "alle 10.000 km", "alle 20.000 km", "alle 30.000 km",
                   "alle 12 Monate", "alle 24 Monate", "alle 48 Monate"]
SERVICE_ROWS = [
    ["Motoröl und Ölfilter wechseln, Ölsiebe reinigen. ( S.105)", "○", "●", "●", "●", "●", "●", "●"],
    ["Fehlerspeicher mit Diagnosetool auslesen.", "○", "●", "●", "●", "●", "●", "●"],
]


def test_unpivot_markers_maps_dots_to_intervals(monkeypatch):
    monkeypatch.setenv("OKF_UNPIVOT_MARKERS", "1")
    out = t.unpivot_matrix(SERVICE_HEADERS, SERVICE_ROWS)
    line = next(ln for ln in out.splitlines() if "Motoröl" in ln)
    assert "alle 10.000 km ●" in line and "nach 1.000 km ○" in line


def test_unpivot_markers_accepts_label_column_header(monkeypatch):
    monkeypatch.setenv("OKF_UNPIVOT_MARKERS", "1")
    headers = ["Arbeit", *SERVICE_HEADERS]           # header row includes the label column
    out = t.unpivot_matrix(headers, SERVICE_ROWS)
    assert "alle 10.000 km ●" in out


def test_unpivot_markers_rejects_count_mismatch(monkeypatch):
    monkeypatch.setenv("OKF_UNPIVOT_MARKERS", "1")
    assert t.unpivot_matrix(SERVICE_HEADERS[:5], SERVICE_ROWS) == ""


def test_unpivot_markers_skips_empty_marks(monkeypatch):
    monkeypatch.setenv("OKF_UNPIVOT_MARKERS", "1")
    rows = [["Nur einmal", "", "●", "", "", "", "", ""]]
    out = t.unpivot_matrix(SERVICE_HEADERS, rows)
    assert "alle 10.000 km ●" in out
    assert "nach 1.000 km" not in out               # the empty first mark must not be rendered


def test_marker_unpivot_off_by_default():
    # No OKF_UNPIVOT_MARKERS set: the dispatcher must not emit marker lines.
    assert t.unpivot_matrix(SERVICE_HEADERS, SERVICE_ROWS) == ""


def test_reconcile_appends_unpivot_block():
    vlm_md = "| TEIL | FXST/I | FXSTD/I | FXSTB/I | FXSTS/I |\n|---|---|---|---|---|"
    body, _conf = t.reconcile(HARLEY_ROWS, vlm_md)
    assert "**Modell-Spalten (Vision):**" in body            # existing behavior kept
    assert "Aufgeschlüsselt" in body and "### FXSTD/I" in body
    assert "- Gesamtlänge: 95,40 in. / 2423,16 mm" in body


# ─── _marker_header_degenerate: the Serviceplan structural-garble gate ───────────────────────
def test_marker_header_degenerate_on_serviceplan_shape():
    rows = [
        ["alle48Monate", "", "", "", "", "", "", ""],
        ["alle24Monate alle12Monate alle30.000km alle20.000km alle10.000km nach1.000km", "",
         "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["Motorölund Ölfilterwechseln, Ölsiebereinigen. ( S.105)", "○", "●", "●", "●", "●", "●", "●"],
    ]
    assert t._marker_header_degenerate(rows) is True


def test_marker_header_degenerate_false_for_value_table():
    # HARLEY_ROWS has no marker rows at all -> False
    assert t._marker_header_degenerate(HARLEY_ROWS) is False


def test_marker_header_degenerate_false_when_header_spans():
    rows = [
        ["Arbeit", "nach 1.000 km", "alle 10.000 km", "alle 20.000 km"],
        ["Motoröl wechseln", "○", "●", "●"],
    ]
    assert t._marker_header_degenerate(rows) is False


def test_tier2_fires_for_degenerate_marker_header(monkeypatch):
    monkeypatch.setenv("OKF_UNPIVOT_MARKERS", "1")
    rows = [
        ["alle48Monate", "", "", "", "", "", "", ""],
        ["alle24Monate alle12Monate alle30.000km alle20.000km alle10.000km nach1.000km", "",
         "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["", "", "", "", "", "", "", ""],
        ["Motorölund Ölfilterwechseln, Ölsiebereinigen. ( S.105)", "○", "●", "●", "●", "●", "●", "●"],
    ]
    monkeypatch.setattr(t, "detect_tables", lambda *a, **k: [
        t.DetectedTable(44, rows, (0, 0, 1, 1), ""),
    ])
    monkeypatch.setattr(t, "render_page_png", lambda *a, **k: b"png")
    vlm_md = ("| nach 1.000 km | alle 10.000 km | alle 20.000 km | alle 30.000 km | "
              "alle 12 Monate | alle 24 Monate | alle 48 Monate |\n|---|---|---|---|---|---|---|")
    out = t.table_concepts("ignored.pdf", transcribe=lambda png: vlm_md)
    assert len(out) == 1
    concept = out[0]
    assert concept.extra["tier"] == 2
    assert "alle 10.000 km ●" in concept.body


def test_reconcile_byte_identical_when_no_unpivot():
    rows = [["A", "B"], ["1", "2"]]
    vlm_md = "| Kopf1 | Kopf2 |\n|---|---|"
    import unittest.mock as um
    body_new, conf_new = t.reconcile(rows, vlm_md)
    with um.patch.object(t, "unpivot_matrix", return_value=""):
        body_old, conf_old = t.reconcile(rows, vlm_md)
    assert body_new == body_old and conf_new == conf_old


# --- staircase marker corroboration (geometry is the column-order ground truth) ---
from offline_rag.okf import tables  # noqa: E402

def _stair_words():
    # 7 interval labels arranged as a diagonal staircase over the marker columns (as measured
    # on the OM Serviceplan p45: top increases while x0 decreases), plus a long data row.
    labels = [("alle48Monate", 478.7, 198), ("alle24Monate", 460.9, 213),
              ("alle12Monate", 443.1, 228), ("alle30.000km", 426.9, 240),
              ("alle20.000km", 409.1, 255), ("alle10.000km", 391.3, 270),
              ("nach1.000km", 372.4, 282)]
    words = [{"text": t, "x0": x, "x1": x + 8, "top": top, "bottom": top + 40}
             for t, x, top in labels]
    words.append({"text": "Fehlerspeicher mit Diagnosetool auslesen und danach etwas",
                  "x0": 100.0, "x1": 340.0, "top": 300, "bottom": 308})
    return words


def test_pretty_label_inserts_unit_spaces():
    assert tables._pretty_label("alle10.000km") == "alle 10.000 km"
    assert tables._pretty_label("alle48Monate") == "alle 48 Monate"
    assert tables._pretty_label("nach1.000km") == "nach 1.000 km"


def test_staircase_from_words_orders_left_to_right():
    got = tables._staircase_from_words(_stair_words(), (99.4, 196.1, 545.4, 725.4))
    assert got == ["nach 1.000 km", "alle 10.000 km", "alle 20.000 km", "alle 30.000 km",
                   "alle 12 Monate", "alle 24 Monate", "alle 48 Monate"]


def test_staircase_from_words_needs_three_lines():
    words = _stair_words()[:2]
    assert tables._staircase_from_words(words, (99.4, 196.1, 545.4, 725.4)) == []


def test_unpivot_markers_with_stair_headers_no_flag(monkeypatch):
    monkeypatch.delenv("OKF_UNPIVOT_MARKERS", raising=False)
    stair = ["nach 1.000 km", "alle 10.000 km", "alle 20.000 km"]
    rows = [["Motoröl wechseln", "○", "●", "●"], ["Rahmen kontrollieren", "", "", "●"]]
    out = tables.unpivot_matrix([], rows, stair_headers=stair)
    assert "- Motoröl wechseln: nach 1.000 km ○ · alle 10.000 km ● · alle 20.000 km ●" in out
    assert "- Rahmen kontrollieren: alle 20.000 km ●" in out


def test_unpivot_stair_count_mismatch_never_guesses():
    stair = ["nach 1.000 km", "alle 10.000 km"]                 # 2 headers, 3 marker columns
    rows = [["Motoröl wechseln", "○", "●", "●"]]
    assert tables.unpivot_matrix([], rows, stair_headers=stair) == ""


def test_reconcile_marker_unpivot_leads_the_body():
    # The dot grid is unreadable anyway and the synthesis packs only the first _FULL_CAP chars —
    # the geometry mapping must come FIRST.
    rows = [["Motoröl wechseln", "○", "●"]]
    stair = ["nach 1.000 km", "alle 10.000 km"]
    body, _conf = tables.reconcile(rows, "", stair_headers=stair)
    assert body.index(tables._STAIR_LABEL) < body.index("| Motoröl wechseln |")
