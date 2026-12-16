# agent/tests/test_okf_fs_tools.py
import json
from pathlib import Path

from offline_rag.okf.fs_tools import make_fs_tools


def _ws(tmp_path) -> Path:
    root = tmp_path / "ws"
    doc = root / "mydoc"
    (doc / "tables").mkdir(parents=True)
    (doc / "figures").mkdir(parents=True)
    (doc / "tables" / "dim.md").write_text(
        "type: table\ntitle: Modellabmessungen\n\n| Gesamtlänge | 2390 mm |\n", encoding="utf-8")
    (doc / "figures" / "seat.md").write_text(
        "type: figure\ntitle: Abbildung 1\n\nSkizze.\n\n![s](mydoc/images/seat.png)\n",
        encoding="utf-8")
    meta = {"slug": "mydoc", "retrieval_index": [
        {"path": "tables/dim.md", "type": "table", "title": "Modellabmessungen",
         "page": 24, "terms": ["modellabmessungen", "gesamtlänge", "gesamtbreite", "mm"]},
        {"path": "figures/seat.md", "type": "figure", "title": "Abbildung 1",
         "page": 40, "terms": ["schlaufe", "sitzbank"]},
    ]}
    (doc / ".okf-doc.json").write_text(json.dumps(meta), encoding="utf-8")
    return root


def _find_tool(root):
    return next(t for t in make_fs_tools(root) if t.name == "find_relevant_concepts")


def _read_tool(root):
    return next(t for t in make_fs_tools(root) if t.name == "read_concept")


def _sections(tmp_path, *names) -> Path:
    root = tmp_path / "ws"
    d = root / "mydoc" / "sections"
    d.mkdir(parents=True)
    for n in names:
        (d / n).write_text(f"type: section\nBODY-{n}\n", encoding="utf-8")
    return root


def test_read_concept_reads_an_exact_path(tmp_path):
    root = _sections(tmp_path, "section-001-foo.md")
    out = _read_tool(root).invoke({"path": "mydoc/sections/section-001-foo.md"})
    assert "BODY-section-001-foo.md" in out


def test_read_concept_recovers_a_mangled_path(tmp_path):
    # The gather agent's bug: it asked for 'section-001-0-0.md' (figure '-RR' suffix glued onto a
    # section). The real concept is 'section-001-inhaltsverzeichnis.md'. read_concept must resolve
    # it by the stable 'section-001' prefix instead of erroring with a wasted call.
    root = _sections(tmp_path, "section-001-inhaltsverzeichnis.md")
    out = _read_tool(root).invoke({"path": "mydoc/sections/section-001-0-0.md"})
    assert "BODY-section-001-inhaltsverzeichnis.md" in out


def test_read_concept_ambiguous_lists_candidates_not_a_guess(tmp_path):
    root = _sections(tmp_path, "section-001-a.md", "section-001-b.md")
    out = _read_tool(root).invoke({"path": "mydoc/sections/section-001-x.md"})
    assert "error" in out.lower()
    assert "section-001-a.md" in out and "section-001-b.md" in out  # candidates, not a wrong read
    assert "BODY-" not in out                                        # did NOT silently read one


def test_read_concept_rejects_outside_the_bundle(tmp_path):
    root = _sections(tmp_path, "section-001-foo.md")
    out = _read_tool(root).invoke({"path": "../../../etc/passwd"})
    assert "outside the bundle" in out


def test_find_returns_table_body_for_spec_question(tmp_path):
    out = _find_tool(_ws(tmp_path)).invoke({"query": "wie lang und wie breit"})
    assert "mydoc/tables/dim.md (table)" in out      # non-indented, workspace-relative
    assert "Gesamtlänge" in out                        # the BODY came back — no separate read needed


def test_find_returns_figure_with_image_link(tmp_path):
    out = _find_tool(_ws(tmp_path)).invoke({"query": "zeig mir die schlaufe"})
    assert "mydoc/figures/seat.md (figure)" in out
    assert "images/seat.png" in out                    # the image link is in the snippet


def test_find_reports_nothing_when_no_match(tmp_path):
    out = _find_tool(_ws(tmp_path)).invoke({"query": "völlig fremdes wort xyz"})
    assert "Keine passenden Konzepte" in out
