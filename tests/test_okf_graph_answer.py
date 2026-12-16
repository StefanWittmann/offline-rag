from pathlib import Path

from offline_rag.okf import graph_answer as ga
from offline_rag.okf.okf import Concept, write_bundle
from offline_rag.okf import links as okf_links


def test_related_targets_parses_related_block():
    body = ("Some prose.\n\n## Related\n"
            "- Abbildung: [Linke Seitenansicht](/d/figures/page-0020-00.md)\n"
            "- Übergeordnet: [Doc](/d/product/d.md)\n")
    assert ga._related_targets(body) == ["d/figures/page-0020-00.md", "d/product/d.md"]


def test_related_targets_empty_without_block():
    assert ga._related_targets("just prose, a [link](/x/y.md) but no Related header") == []


def _build_linked_bundle(tmp_path) -> Path:
    """A tiny cross-linked workspace: a section that cites Abbildung 8 + the figure it links to."""
    cs = [
        Concept(type="product", path="product/d.md", title="Doc", body="overview"),
        Concept(type="section", path="sections/s-bedienung.md", title="Bedienung",
                body="Siehe Abbildung 8. Der Gasdrehgriff regelt die Drehzahl.", extra={"index": 1},
                links=["/product/d.md"]),
        Concept(type="figure", path="figures/page-0020-00.md", title="Abbildung 8. Ansicht",
                body="Eine Seitenansicht.\n\n![Abbildung 8](d/images/page-0020-00.png)",
                extra={"page": 20}),
    ]
    okf_links.add_cross_links(cs)               # populates ## Related (section↔figure)
    root = tmp_path / "ws"
    write_bundle(cs, root / "d", title="d", description="t", method="m")
    # workspace index sidecar so load_workspace_index/ri.search find the concepts
    from offline_rag.okf import retrieval_index as ri
    import json
    idx = ri.build(cs)
    (root / "d" / ".okf-doc.json").write_text(json.dumps({"retrieval_index": idx}), encoding="utf-8")
    return root


def test_graph_answer_expands_anchor_to_linked_figure(tmp_path):
    root = _build_linked_bundle(tmp_path)
    msgs = ga.build_graph_answer_messages(root, "Wie funktioniert die Bedienung?", [])
    tool_text = next(m.content for m in msgs if getattr(m, "name", None) == "find_relevant_concepts")
    # the section anchors and its Related edge pulls in the figure it cites
    assert "d/sections/s-bedienung.md" in tool_text
    assert "d/figures/page-0020-00.md" in tool_text     # reached via the ## Related edge (1-hop)


def test_grep_fallback_finds_concept_by_token(tmp_path):
    root = _build_linked_bundle(tmp_path)
    msgs = ga.build_grep_answer_messages(root, "Gasdrehgriff", [])
    tool_text = next(m.content for m in msgs if getattr(m, "name", None) == "find_relevant_concepts")
    assert "d/sections/s-bedienung.md" in tool_text      # grep matched the token in the body


import pytest


@pytest.mark.parametrize("q,expected", [
    ("gib mir eine Zusammenfassung", True),
    ("fasse das Dokument zusammen", True),
    ("was sind die kernaussagen des dokuments?", True),
    ("erstelle mir einen spickzettel", True),
    ("stelle mir 5 Multiple Choice fragen", True),
    ("erkläre mir jede karteikarte", True),
    ("erstelle einen ausführlichen bericht", True),
    ("worum geht es?", True),
    ("gib mir eine summary", True),
    ("Wie funktioniert die Bedienung?", False),
    ("Welchen Reifendruck braucht das Vorderrad?", False),
])
def test_is_overview_intent(q, expected):
    assert ga.is_overview_intent(q) is expected


def test_overview_paths_orders_product_section_figure_and_caps(tmp_path):
    root = tmp_path / "ws"
    for rel in ("d/figures/f.md", "d/product/p.md", "d/sections/s.md",
                "d/index.md", "d/figures/index.md"):       # the index.md files are reserved
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("x", encoding="utf-8")
    entries = [{"path": "d/figures/f.md", "type": "figure"},
               {"path": "d/product/p.md", "type": "product"},
               {"path": "d/sections/s.md", "type": "section"}]
    assert ga._overview_paths(root, entries) == ["d/product/p.md", "d/sections/s.md", "d/figures/f.md"]
    # A large workspace (> cap concept files) keeps keyword anchoring → no wholesale pack.
    big = tmp_path / "big"
    for i in range(ga._OVERVIEW_MAX_CONCEPTS + 1):
        (big / "d" / "sections").mkdir(parents=True, exist_ok=True)
        (big / "d" / "sections" / f"s{i}.md").write_text("x", encoding="utf-8")
    assert ga._overview_paths(big, []) == []


def test_overview_prompt_packs_whole_small_workspace(tmp_path):
    # A generic summary prompt anchors no keyword, but must NOT dead-end: it packs every concept.
    root = _build_linked_bundle(tmp_path)
    msgs = ga.build_graph_answer_messages(root, "gib mir eine Zusammenfassung", [])
    tool_text = next(m.content for m in msgs if getattr(m, "name", None) == "find_relevant_concepts")
    assert "Keine passenden Konzepte" not in tool_text
    assert "d/product/d.md" in tool_text
    assert "d/sections/s-bedienung.md" in tool_text
    assert "d/figures/page-0020-00.md" in tool_text         # the whole small workspace is present


def test_unanchored_query_packs_whole_small_workspace(tmp_path):
    # A query that matches no keyword (and isn't overview-intent) also falls back to the whole doc
    # rather than "Keine passenden Konzepte gefunden".
    root = _build_linked_bundle(tmp_path)
    msgs = ga.build_graph_answer_messages(root, "zzzqqq xyzzy", [])
    tool_text = next(m.content for m in msgs if getattr(m, "name", None) == "find_relevant_concepts")
    assert "Keine passenden Konzepte" not in tool_text
    assert "d/product/d.md" in tool_text


def test_specific_anchored_query_does_not_dump_whole_doc(tmp_path):
    # Regression: a SPECIFIC question that anchors keeps the focused anchor+neighbour path (the
    # overview fallback only fires for overview-intent or zero-anchor queries).
    root = _build_linked_bundle(tmp_path)
    msgs = ga.build_graph_answer_messages(root, "Wie funktioniert die Bedienung?", [])
    tool_text = next(m.content for m in msgs if getattr(m, "name", None) == "find_relevant_concepts")
    assert "d/sections/s-bedienung.md" in tool_text         # anchored on the section, as before


def test_graph_answer_preloaded_entries_same_result(tmp_path):
    """Passing preloaded entries to build_graph_answer_messages yields the SAME ToolMessage
    content as the on-disk path — pure internal-caching change, no behaviour difference."""
    from offline_rag.okf import retrieval_index as ri
    root = _build_linked_bundle(tmp_path)
    msgs_disk = ga.build_graph_answer_messages(root, "Wie funktioniert die Bedienung?", [])
    entries = ri.load_workspace_index(root)
    msgs_pre = ga.build_graph_answer_messages(
        root, "Wie funktioniert die Bedienung?", [], entries=entries)
    disk_text = next(m.content for m in msgs_disk if getattr(m, "name", None) == "find_relevant_concepts")
    pre_text = next(m.content for m in msgs_pre if getattr(m, "name", None) == "find_relevant_concepts")
    assert disk_text == pre_text


def test_grep_preloaded_entries_same_result(tmp_path):
    """Passing preloaded entries to build_grep_answer_messages yields the SAME ToolMessage
    content as the on-disk path — pure internal-caching change, no behaviour difference."""
    from offline_rag.okf import retrieval_index as ri
    root = _build_linked_bundle(tmp_path)
    msgs_disk = ga.build_grep_answer_messages(root, "Gasdrehgriff", [])
    entries = ri.load_workspace_index(root)
    msgs_pre = ga.build_grep_answer_messages(root, "Gasdrehgriff", [], entries=entries)
    disk_text = next(m.content for m in msgs_disk if getattr(m, "name", None) == "find_relevant_concepts")
    pre_text = next(m.content for m in msgs_pre if getattr(m, "name", None) == "find_relevant_concepts")
    assert disk_text == pre_text


def _build_fig_table_bundle(tmp_path) -> Path:
    """A page-24 figure (VLM read, ambiguous grid) + the same-page table concept (deterministic
    unpivot) — the FXSTDI seat-height constellation."""
    cs = [
        Concept(type="product", path="product/d.md", title="Doc", body="overview"),
        Concept(type="figure", path="figures/page-0024-00.md", title="ABMESSUNGEN",
                body="Sattelhöhe 26,10 662,94 26,00 660,40\n\n![S. 24](d/images/p24.png)",
                extra={"page": 24}),
        Concept(type="table", path="tables/p0024-00-modellabmessungen.md",
                title="Tabelle 1. Modellabmessungen",
                body="### FXSTD/I\n- Sattelhöhe: 26,00 in. / 660,40 mm", extra={"page": 24}),
    ]
    root = tmp_path / "ws"
    write_bundle(cs, root / "d", title="d", description="t", method="m")
    from offline_rag.okf import retrieval_index as ri
    import json
    (root / "d" / ".okf-doc.json").write_text(
        json.dumps({"retrieval_index": ri.build(cs)}), encoding="utf-8")
    return root


def test_same_page_table_inserted_ahead_of_figure_anchor(tmp_path):
    # When a figure anchors, its page's deterministic TABLE concept must be packed AHEAD of it —
    # the figure's ambiguous grid caused the FXSTDI seat-height misread (the "660" eval red).
    root = _build_fig_table_bundle(tmp_path)
    msgs = ga.build_graph_answer_messages(root, "Wie hoch ist die Sitzhöhe?", [])
    tool_text = next(m.content for m in msgs if getattr(m, "name", None) == "find_relevant_concepts")
    table_pos = tool_text.find("d/tables/p0024-00-modellabmessungen.md")
    figure_pos = tool_text.find("d/figures/page-0024-00.md")
    assert table_pos != -1 and figure_pos != -1
    assert table_pos < figure_pos


def test_image_intent_keeps_figure_anchors_unshuffled(tmp_path):
    # For an image-intent question the figure IS the answer — no table insertion.
    root = _build_fig_table_bundle(tmp_path)
    msgs = ga.build_graph_answer_messages(root, "Zeig mir ein Bild der Abmessungen",
                                          [], image_intent=True)
    tool_text = next(m.content for m in msgs if getattr(m, "name", None) == "find_relevant_concepts")
    figure_pos = tool_text.find("d/figures/page-0024-00.md")
    table_pos = tool_text.find("d/tables/p0024-00-modellabmessungen.md")
    assert figure_pos != -1
    # table may appear via its own anchor score, but never INSERTED ahead of the figure
    assert table_pos == -1 or figure_pos < table_pos


def _fig_footnote_entries():
    return [
        {"path": "d/sections/section-014-safe.md", "type": "section", "page": 20},
        {"path": "d/sections/section-016-heavy-rain.md", "type": "section", "page": 20},
        {"path": "d/sections/section-017-wartung.md", "type": "section", "page": 23},
        {"path": "d/figures/page-0021-00.md", "type": "figure", "page": 21},
        {"path": "d/figures/page-0012-00.md", "type": "figure", "page": 12},
    ]


def test_page_text_section_follows_figure_anchor():
    # The figure shows "2301*"; the footnote saying what the star means sits in the section that
    # runs over that page (started on page 20, last in document order) — it must come right after.
    entries = _fig_footnote_entries()
    meta = {e["path"]: e for e in entries}
    out = ga._add_page_text(["d/figures/page-0021-00.md", "d/figures/page-0012-00.md"],
                            entries, meta)
    assert out == ["d/figures/page-0021-00.md", "d/sections/section-016-heavy-rain.md",
                   "d/figures/page-0012-00.md"]


def test_page_text_not_duplicated_and_bounded():
    entries = _fig_footnote_entries() + [
        {"path": "d/figures/page-0024-00.md", "type": "figure", "page": 24},
        {"path": "d/figures/page-0025-00.md", "type": "figure", "page": 25},
    ]
    meta = {e["path"]: e for e in entries}
    anchors = ["d/sections/section-016-heavy-rain.md", "d/figures/page-0021-00.md",
               "d/figures/page-0024-00.md", "d/figures/page-0025-00.md"]
    out = ga._add_page_text(anchors, entries, meta)
    assert out.count("d/sections/section-016-heavy-rain.md") == 1
    assert out.count("d/sections/section-017-wartung.md") == 1
    assert len(out) == len(anchors) + 1


def test_page_text_ignores_figures_before_any_section():
    entries = [{"path": "d/sections/s.md", "type": "section", "page": 9},
               {"path": "d/figures/page-0003-00.md", "type": "figure", "page": 3}]
    meta = {e["path"]: e for e in entries}
    assert ga._add_page_text(["d/figures/page-0003-00.md"], entries, meta) == [
        "d/figures/page-0003-00.md"]
