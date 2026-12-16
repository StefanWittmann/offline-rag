import json

from offline_rag.okf import workspace as ws
from offline_rag.okf.answer import OkfAnswer


def _bundle(tmp_path):
    root = tmp_path / "ws"
    fig = root / "mydoc" / "figures"
    fig.mkdir(parents=True)
    (root / "mydoc" / "images").mkdir()
    (root / "mydoc" / "images" / "page-0007.png").write_bytes(b"\x89PNG\r\n")
    (fig / "page-0007.md").write_text(
        "type: figure\n\nBreite 1020 mm\n\n![Seite 7](mydoc/images/page-0007.png)\n",
        encoding="utf-8")
    pages = root / "mydoc" / "pages"
    pages.mkdir()
    (pages / "page-005.md").write_text("type: page\n\nMotorvarianten …\n", encoding="utf-8")
    return root


def test_primary_cited_figure_source_is_imaged(tmp_path):
    # Gap-A: a figure cited as the SOURCE of an answer (cited_concepts, non-table) — e.g. a how-to /
    # „wie sieht … aus" turn grounded in a diagram — now has its image surfaced (the PRIMARY figure
    # source, capped to one). (Previously this was text-only; the v0.74 gallery guard is preserved for
    # the NO-citation touched fallback — see test_consulted_but_not_cited_figures_are_not_imaged.)
    root = _bundle(tmp_path)
    data = OkfAnswer(answer="Die Breite ist 1020 mm.",
                     cited_concepts=["mydoc/figures/page-0007.md"])
    out = ws.build_answer_with_sources(data, "T1", root, ["mydoc/figures/page-0007.md"])
    assert out.startswith("Die Breite ist 1020 mm.")
    assert "**Quellen**" in out
    assert "1. mydoc — figures page-0007" in out
    assert "/api/okf-images/T1/mydoc/images/page-0007.png" in out   # primary figure source imaged
    assert "\n\n\n" not in out


def test_table_bodied_figure_source_is_not_imaged(tmp_path):
    # A spec/dims TABLE rendered as a figure, cited as the source of a VALUES answer, is NOT
    # auto-imaged (it's a values source, not a picture) — so a dimensions answer stays text-only.
    root = _bundle(tmp_path)
    (root / "mydoc" / "images" / "page-0024.png").write_bytes(b"\x89PNG\r\n")
    (root / "mydoc" / "figures" / "page-0024.md").write_text(
        "type: figure\n\n| Länge | 2301 mm |\n| --- | --- |\n\n![Seite 24](mydoc/images/page-0024.png)\n",
        encoding="utf-8")
    data = OkfAnswer(answer="Die Länge ist 2301 mm.",
                     cited_concepts=["mydoc/figures/page-0024.md"])
    out = ws.build_answer_with_sources(data, "T1", root, ["mydoc/figures/page-0024.md"])
    assert "/api/okf-images/" not in out          # table-bodied figure → listed, NOT imaged


def test_hallucinated_citation_falls_back_to_touched(tmp_path):
    # The model cited a path that was NOT actually consulted — drop it; fall back to the
    # ground-truth touched set so the answer still lists a real source.
    root = _bundle(tmp_path)
    data = OkfAnswer(answer="Die Geldpolitik bleibt restriktiv.",
                     cited_concepts=["mydoc/erfunden/ghost.md"])
    out = ws.build_answer_with_sources(data, "T1", root, ["mydoc/pages/page-005.md"])
    assert "1. mydoc — pages page-005" in out
    assert "ghost" not in out
    assert "/api/okf-images/" not in out                 # non-figure → no image


def test_empty_citations_fall_back_to_touched(tmp_path):
    root = _bundle(tmp_path)
    data = OkfAnswer(answer="Die Geldpolitik bleibt restriktiv.")
    out = ws.build_answer_with_sources(data, "T1", root, ["mydoc/pages/page-005.md"])
    assert out.startswith("Die Geldpolitik bleibt restriktiv.")
    assert "1. mydoc — pages page-005" in out


def test_cited_figure_renders_image(tmp_path):
    root = _bundle(tmp_path)
    (root / "mydoc" / "images" / "page-0009.png").write_bytes(b"\x89PNG\r\n")
    (root / "mydoc" / "figures" / "page-0009.md").write_text(
        "type: figure\n\nHeck\n\n![Seite 9](mydoc/images/page-0009.png)\n", encoding="utf-8")
    data = OkfAnswer(answer="Hier die Vorderansicht.",
                     cited_figures=["mydoc/figures/page-0007.md"])
    touched = ["mydoc/figures/page-0007.md", "mydoc/figures/page-0009.md"]
    out = ws.build_answer_with_sources(data, "T1", root, touched)
    assert out.count("/api/okf-images/") == 1                       # only the cited figure
    assert "/api/okf-images/T1/mydoc/images/page-0007.png" in out
    assert "page-0009" not in out                                   # consulted-but-not-cited → no dump


def test_consulted_but_not_cited_figures_are_not_imaged(tmp_path):
    # cited=[] (prose answer) → figures are LISTED as text fallback but their images are NOT
    # dumped (the v0.74 thumbnail-gallery guard).
    root = _bundle(tmp_path)
    data = OkfAnswer(answer="Das Produkt ist die 701 Supermoto.")
    out = ws.build_answer_with_sources(data, "T1", root, ["mydoc/figures/page-0007.md"])
    assert out.startswith("Das Produkt ist")
    assert "1. mydoc — figures page-0007" in out
    assert "/api/okf-images/" not in out


def test_cap_and_extra_note(tmp_path):
    root = _bundle(tmp_path)
    touched = [f"mydoc/pages/page-{i:03d}.md" for i in range(10)]   # 10 > MAX_SOURCES (8)
    data = OkfAnswer(answer="x")
    out = ws.build_answer_with_sources(data, "T1", root, touched)
    assert "8. mydoc — pages page-007" in out
    assert "9. mydoc" not in out
    assert "… und 2 weitere Konzepte durchsucht." in out


def test_no_touched_returns_stripped_answer(tmp_path):
    root = _bundle(tmp_path)
    data = OkfAnswer(answer="Keine Quelle.")
    out = ws.build_answer_with_sources(data, "T1", root, [])
    assert out == "Keine Quelle." and "**Quellen**" not in out


def test_leading_stray_token_stripped(tmp_path):
    root = _bundle(tmp_path)
    out = ws.build_answer_with_sources(OkfAnswer(answer="thought\n\nDie Antwort."), "T1", root, [])
    assert out == "Die Antwort."


def test_hallucinated_inline_image_link_dropped(tmp_path):
    # REGRESSION: a model-invented image link in the answer text whose target does not exist must
    # not render as a broken image (CLAUDE.md mandate — keep the existence guard).
    root = _bundle(tmp_path)
    data = OkfAnswer(answer="Bild:\n![Motorrad](images/motorrad.png)")
    out = ws.build_answer_with_sources(data, "T1", root, [])
    assert "images/motorrad.png" not in out
    assert "/api/okf-images/T1/images/motorrad.png" not in out


def test_inline_served_image_from_previous_turn_is_dropped(tmp_path):
    # REGRESSION (image context-bleed, 2026-06-22): after several turns the model copies a PRIOR
    # answer's served image link into THIS answer (the prior answer's rendered ![](…) markdown is
    # in the convo history fed to the synthesis). If that figure was NOT consulted this turn, it
    # must be dropped — else a previous question's image bleeds into the current answer.
    root = _bundle(tmp_path)
    data = OkfAnswer(answer="Dazu nochmal:\n![Seite 7](/api/okf-images/T1/mydoc/images/page-0007.png)")
    out = ws.build_answer_with_sources(data, "T1", root, ["mydoc/pages/page-005.md"])  # page-0007 NOT touched
    assert "/api/okf-images/" not in out               # stale figure image dropped


def test_inline_bundle_image_for_untouched_figure_is_dropped(tmp_path):
    # Same bleed via a bundle-relative link the model copied/hallucinated for a figure it did NOT
    # consult this turn (the file EXISTS, so the old existence-only guard would have served it).
    root = _bundle(tmp_path)
    data = OkfAnswer(answer="Bild:\n![Seite 7](mydoc/images/page-0007.png)")
    out = ws.build_answer_with_sources(data, "T1", root, ["mydoc/pages/page-005.md"])  # page-0007 NOT touched
    assert "/api/okf-images/" not in out and "page-0007" not in out


def test_real_inline_image_in_answer_is_served_and_not_doubled(tmp_path):
    # If the answer text itself inlines a real figure image, it is served — and the same figure
    # is NOT also rendered again under Quellen.
    root = _bundle(tmp_path)
    data = OkfAnswer(answer="Hier:\n![Seite 7](mydoc/images/page-0007.png)",
                     cited_figures=["mydoc/figures/page-0007.md"])
    out = ws.build_answer_with_sources(data, "T1", root, ["mydoc/figures/page-0007.md"])
    assert out.count("/api/okf-images/") == 1                       # served once, not doubled
    assert "(mydoc/images/page-0007.png)" not in out               # rewritten to served URL


def test_same_image_emitted_twice_in_answer_is_deduped(tmp_path):
    # REGRESSION (Multistrada "zweimal den gleichen Bild"): the model occasionally emits the SAME
    # figure image link twice in the prose (or a stem mismatch defeats the per-source guard) —
    # render each served image AT MOST ONCE across the whole answer (body + Quellen).
    root = _bundle(tmp_path)
    data = OkfAnswer(answer=(
        "Vorderansicht:\n![Seite 7](mydoc/images/page-0007.png)\n\n"
        "Und hier nochmal dasselbe Bild:\n![Seite 7](mydoc/images/page-0007.png)"),
        cited_figures=["mydoc/figures/page-0007.md"])
    out = ws.build_answer_with_sources(data, "T1", root, ["mydoc/figures/page-0007.md"])
    assert out.count("/api/okf-images/T1/mydoc/images/page-0007.png") == 1   # deduped to one


def test_image_figure_relpath_maps_region_naming():
    # new per-region naming AND legacy page naming both map to their figure concept
    assert ws._image_figure_relpath("doc/images/page-0003-01.png") == "doc/figures/page-0003-01.md"
    assert ws._image_figure_relpath("/api/okf-images/T/doc/images/page-0003-01.png") \
        == "doc/figures/page-0003-01.md"
    assert ws._image_figure_relpath("doc/images/page-0003.png") == "doc/figures/page-0003.md"


def test_page_for_reads_pdf_page_from_index(tmp_path):
    root = tmp_path / "ws"
    (root / "om").mkdir(parents=True)
    (root / "om" / ws.DOC_META).write_text(json.dumps({"retrieval_index": [
        {"path": "figures/page-0020-00.md", "page": 20, "type": "figure"},
        {"path": "sections/s.md", "page": 18, "type": "section"},
        {"path": "sections/nopage.md", "page": None, "type": "section"},
    ]}), encoding="utf-8")
    assert ws._page_for(root, "om/figures/page-0020-00.md") == 21   # index 20 → Seite 21
    assert ws._page_for(root, "om/sections/s.md") == 19
    assert ws._page_for(root, "om/sections/nopage.md") is None      # page-less → None
    assert ws._page_for(root, "om/sections/missing.md") is None     # not in index
    assert ws._page_for(root, "gone/x.md") is None                  # no such doc/index
    assert ws._page_for(root, "noslash") is None                    # malformed path


def test_page_for_uses_preloaded_page_index(tmp_path):
    """_page_for skips the disk read and returns the same 1-based page from a preloaded map."""
    root = tmp_path / "ws"
    (root / "om").mkdir(parents=True)   # no .okf-doc.json written — disk fallback would return None
    page_index = {
        "om/figures/page-0020-00.md": 21,
        "om/sections/s.md": 19,
    }
    assert ws._page_for(root, "om/figures/page-0020-00.md", page_index) == 21
    assert ws._page_for(root, "om/sections/s.md", page_index) == 19
    assert ws._page_for(root, "om/sections/missing.md", page_index) is None   # absent → None
    assert ws._page_for(root, "/om/figures/page-0020-00.md", page_index) == 21  # leading / stripped


def test_quellen_with_preloaded_page_index_same_as_disk(tmp_path):
    """build_answer_with_sources produces IDENTICAL Quellen output when given a preloaded
    page_index — pure caching change, no behaviour difference."""
    root = _bundle(tmp_path)
    (root / "mydoc" / ws.DOC_META).write_text(json.dumps({"retrieval_index": [
        {"path": "figures/page-0007.md", "page": 6, "type": "figure"}]}), encoding="utf-8")
    data = OkfAnswer(answer="Die Breite ist 1020 mm.",
                     cited_concepts=["mydoc/figures/page-0007.md"])
    touched = ["mydoc/figures/page-0007.md"]
    # Disk path (existing behaviour)
    out_disk = ws.build_answer_with_sources(data, "T1", root, touched)
    # Preloaded page_index path
    page_index = {"mydoc/figures/page-0007.md": 7}   # page 6 (0-based) → 7 (1-based)
    out_pre = ws.build_answer_with_sources(data, "T1", root, touched, page_index=page_index)
    assert out_disk == out_pre                         # identical output — pure cache, no diff
    assert "1. mydoc · Seite 7" in out_pre


def test_quellen_cites_original_pdf_page(tmp_path):
    root = _bundle(tmp_path)   # creates mydoc/figures/page-0007.md + images/page-0007.png
    (root / "mydoc" / ws.DOC_META).write_text(json.dumps({"retrieval_index": [
        {"path": "figures/page-0007.md", "page": 6, "type": "figure"}]}), encoding="utf-8")
    data = OkfAnswer(answer="Die Breite ist 1020 mm.",
                     cited_concepts=["mydoc/figures/page-0007.md"])
    out = ws.build_answer_with_sources(data, "T1", root, ["mydoc/figures/page-0007.md"])
    assert "1. mydoc · Seite 7" in out                 # page 6 (0-based) → "Seite 7"
    assert "figures page-0007" not in out              # the .md-path label is replaced
    assert "/api/okf-images/T1/mydoc/images/page-0007.png" in out   # the image still renders


def test_quellen_falls_back_to_label_when_no_page(tmp_path):
    root = _bundle(tmp_path)   # NO .okf-doc.json → no page known
    data = OkfAnswer(answer="Die Breite ist 1020 mm.",
                     cited_concepts=["mydoc/figures/page-0007.md"])
    out = ws.build_answer_with_sources(data, "T1", root, ["mydoc/figures/page-0007.md"])
    assert "1. mydoc — figures page-0007" in out       # unchanged behaviour for page-less bundles
    assert "Seite" not in out


def test_quellen_dedupes_same_page(tmp_path):
    # Several concepts on the SAME PDF page collapse to a single „· Seite N" line (no „Seite 6" ×3).
    root = _bundle(tmp_path)
    (root / "mydoc" / ws.DOC_META).write_text(json.dumps({"retrieval_index": [
        {"path": "sections/a.md", "page": 5, "type": "section"},
        {"path": "sections/b.md", "page": 5, "type": "section"},
        {"path": "sections/c.md", "page": 8, "type": "section"},
    ]}), encoding="utf-8")
    data = OkfAnswer(answer="X.", cited_concepts=[
        "mydoc/sections/a.md", "mydoc/sections/b.md", "mydoc/sections/c.md"])
    out = ws.build_answer_with_sources(data, "T1", root, [
        "mydoc/sections/a.md", "mydoc/sections/b.md", "mydoc/sections/c.md"])
    assert out.count("Seite 6") == 1          # page index 5 → „Seite 6", listed once (a + b merged)
    assert "1. mydoc · Seite 6" in out
    assert "2. mydoc · Seite 9" in out        # the distinct page (index 8) is the SECOND line
    assert "3." not in out.split("**Quellen**")[1]   # only two numbered sources after dedup


def test_product_overview_label_is_uebersicht(tmp_path):
    # The product-overview concept has no single PDF page → falls back to a clean „Übersicht" label,
    # not the raw „product <doc>" stem.
    root = _bundle(tmp_path)   # no .okf-doc.json → page-less → fallback label path
    data = OkfAnswer(answer="X.", cited_concepts=["mydoc/product/mydoc.md"])
    out = ws.build_answer_with_sources(data, "T1", root, ["mydoc/product/mydoc.md"])
    assert "1. mydoc — Übersicht" in out
    assert "product mydoc" not in out


def test_quellen_uses_doc_title_when_present(tmp_path):
    # When meta carries a display title (Task 2: image-only docs get a topic title), Quellen
    # renders the title instead of the bare slug — e.g. „Mein Thema — figures page-0007"
    # rather than „mydoc — figures page-0007".
    root = _bundle(tmp_path)
    (root / "mydoc" / ws.DOC_META).write_text(
        json.dumps({"slug": "mydoc", "title": "Mein Thema"}), encoding="utf-8")
    data = OkfAnswer(answer="Die Breite ist 1020 mm.",
                     cited_concepts=["mydoc/figures/page-0007.md"])
    out = ws.build_answer_with_sources(data, "T1", root, ["mydoc/figures/page-0007.md"])
    assert "Mein Thema" in out
    assert "mydoc — figures" not in out   # raw slug must NOT appear as the citation label


def test_quellen_falls_back_to_slug_when_no_title(tmp_path):
    # When meta exists but has no title key, the slug is used as before (fallback).
    root = _bundle(tmp_path)
    (root / "mydoc" / ws.DOC_META).write_text(
        json.dumps({"slug": "mydoc"}), encoding="utf-8")  # no "title" key
    data = OkfAnswer(answer="Die Breite ist 1020 mm.",
                     cited_concepts=["mydoc/figures/page-0007.md"])
    out = ws.build_answer_with_sources(data, "T1", root, ["mydoc/figures/page-0007.md"])
    assert "1. mydoc — figures page-0007" in out


def test_quellen_title_with_page(tmp_path):
    # When both a title AND a page are known, the Quellen line shows „<title> · Seite N".
    root = _bundle(tmp_path)
    (root / "mydoc" / ws.DOC_META).write_text(json.dumps({
        "slug": "mydoc",
        "title": "Mein Thema",
        "retrieval_index": [{"path": "figures/page-0007.md", "page": 6, "type": "figure"}],
    }), encoding="utf-8")
    data = OkfAnswer(answer="Die Breite ist 1020 mm.",
                     cited_concepts=["mydoc/figures/page-0007.md"])
    out = ws.build_answer_with_sources(data, "T1", root, ["mydoc/figures/page-0007.md"])
    assert "1. Mein Thema · Seite 7" in out
    assert "mydoc · Seite" not in out
