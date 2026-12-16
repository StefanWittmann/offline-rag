import json as _json
from pathlib import Path

import httpx
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from offline_rag.config import OMLX_BASE_URL
from offline_rag.okf import workspace as ws
from offline_rag.okf.build_hybrid import build
from offline_rag.okf.okf import write_bundle
from offline_rag.okf.workspace import _synth_instruction


def _bundle(tmp_path) -> Path:
    root = tmp_path / "ws"
    concepts = build("# Doc\n\n## A\ntext\n\n## B\ntext\n", product="doc")
    write_bundle(concepts, root / "doc", title="doc", description="t", method="hybrid")
    return root


def test_count_figures_excludes_reserved_index(tmp_path):
    root = tmp_path / "ws"
    figs = root / "doc" / "figures"
    figs.mkdir(parents=True)
    (figs / "page-0001.md").write_text("type: figure\n", encoding="utf-8")
    (figs / "page-0002.md").write_text("type: figure\n", encoding="utf-8")
    (figs / "index.md").write_text("# figures\n", encoding="utf-8")   # reserved — must NOT count
    assert ws.count_figures(root) == 2


def test_count_concepts_excludes_index_and_log(tmp_path):
    root = _bundle(tmp_path)
    # write_bundle creates index.md + log.md (reserved) — count must exclude them.
    n = ws.count_concepts(root)
    md_files = list(root.rglob("*.md"))
    reserved = [p for p in md_files if p.name in ("index.md", "log.md")]
    assert n == len(md_files) - len(reserved)


def test_rewrite_index_lists_documents(tmp_path):
    root = _bundle(tmp_path)
    ws.rewrite_index(root)
    text = (root / "index.md").read_text(encoding="utf-8")
    assert "doc" in text and text.startswith("# Workspace")


def test_retrieval_stats_counts_unique_reads_and_calls():
    messages = [
        HumanMessage(content="how many releases?"),
        AIMessage(content="", tool_calls=[
            {"name": "grep_concepts", "args": {"regex": "^type: release"}, "id": "1"},
        ]),
        ToolMessage(content="40 matches\n...", tool_call_id="1"),
        AIMessage(content="", tool_calls=[
            {"name": "read_concept", "args": {"path": "doc/releases/r-001.md"}, "id": "2"},
            {"name": "read_concept", "args": {"path": "doc/releases/r-001.md"}, "id": "3"},
        ]),
        ToolMessage(content="...", tool_call_id="2"),
        ToolMessage(content="...", tool_call_id="3"),
        AIMessage(content="40 releases."),
    ]
    stats = ws.retrieval_stats(messages, total_concepts=412)
    assert stats["pulled"] == 1          # one UNIQUE concept read
    assert stats["total"] == 412
    assert stats["tool_calls"] == 3      # 1 grep + 2 reads
    assert stats["pct"] == round(100 * 1 / 412, 2)


def _omlx_up() -> bool:
    try:
        httpx.get(OMLX_BASE_URL.rstrip("/") + "/models", timeout=2.0)
        return True
    except Exception:
        return False


def test_ingest_greeting_single_and_multi_doc():
    # Deterministic post-ingest greeting (no LLM, no roadmap). Single doc → „<slug>" wurde
    # eingelesen … + counts; multi-doc → a combined opener + one line per doc.
    one = ws.ingest_greeting([{"slug": "multistrada"}], 388, 94)
    assert "multistrada" in one and "388 Konzepte" in one and "94 Abbildungen" in one
    multi = ws.ingest_greeting([{"slug": "alpha"}, {"slug": "beta"}], 10, 2)
    assert "2 Dokumente" in multi and "alpha" in multi and "beta" in multi
    assert ws.ingest_greeting([], 0, 0).startswith("✅ Workspace bereit")


def test_build_doc_reports_phase_sequence(monkeypatch, tmp_path):
    # Offline: stub every heavy half and assert build_doc_into_workspace announces the pipeline
    # phases in order via the progress callback (text → figures → tables).
    from offline_rag.okf.okf import Concept
    monkeypatch.setattr("offline_rag.okf.extract.extract_page_texts", lambda p: ["p0"])
    monkeypatch.setattr("offline_rag.okf.extract.figure_page_indices", lambda *a, **k: [])
    monkeypatch.setattr("offline_rag.okf.build_hybrid.build", lambda md, product: [
        Concept(type="product", path=f"product/{product}.md", title=product, body="x")])
    monkeypatch.setattr("offline_rag.okf.vision.figure_concepts", lambda *a, **k: [])
    monkeypatch.setattr("offline_rag.okf.tables.table_concepts", lambda *a, **k: [])
    seen: list[str] = []
    ws.build_doc_into_workspace("doc", b"%PDF-1.4", tmp_path,
                                progress=lambda phase, **kw: seen.append(phase))
    first = []
    for p in seen:
        if p not in first:
            first.append(p)
    assert first == ["text", "figures", "tables"]


def test_build_writes_neutral_links_and_sidecar(tmp_path):
    # a tiny PDF-less unit: drive the neutral-link + sidecar path via a fake builder
    # is not possible offline (needs OCR), so this asserts the helper contract on a
    # hand-made bundle instead.
    root = tmp_path / "ws"
    doc = root / "mydoc"
    (doc / "images").mkdir(parents=True)
    (doc / "figures").mkdir()
    (doc / "figures" / "page-0001.md").write_text(
        "type: figure\n\n![Seite 1](mydoc/images/page-0001.png)\n", encoding="utf-8")
    (doc / ".okf-doc.json").write_text(_json.dumps(ws.manifest.doc_entry(
        "mydoc", "deadbeef", "2026-06-20T00:00:00Z", "hybrid+vision", 1, 1)), encoding="utf-8")
    meta = ws.collect_doc_meta(root)
    assert len(meta) == 1 and meta[0]["slug"] == "mydoc" and meta[0]["source_sha256"] == "deadbeef"
    assert ws.doc_meta(root, "mydoc")["figure_count"] == 1
    assert ws.doc_meta(root, "missing") is None
    # neutral link contract: no thread_id, no /api/ in the figure concept
    txt = (doc / "figures" / "page-0001.md").read_text(encoding="utf-8")
    assert "/api/okf-images" not in txt and "mydoc/images/page-0001.png" in txt


def test_retrieval_stats_counts_grep_and_read():
    # an AIMessage that called grep twice + read_concept once, then the grep tool results
    ai = AIMessage(content="", tool_calls=[
        {"name": "grep_concepts", "args": {"regex": "Länge"}, "id": "1"},
        {"name": "grep_concepts", "args": {"regex": "Breite"}, "id": "2"},
        {"name": "read_concept", "args": {"path": "doc/pages/page-005.md"}, "id": "3"},
    ])
    grep1 = ToolMessage(name="grep_concepts", tool_call_id="1",
                        content="1 matches\ndoc/figures/page-0399.md:12: Länge 2301 mm")
    grep2 = ToolMessage(name="grep_concepts", tool_call_id="2",
                        content="2 matches\ndoc/figures/page-0399.md:13: Breite 1020 mm\n… (+0 more)")
    stats = ws.retrieval_stats([ai, grep1, grep2], total_concepts=529)
    # touched = {doc/figures/page-0399.md, doc/pages/page-005.md} = 2 distinct concepts
    assert stats["pulled"] == 2
    assert stats["tool_calls"] == 3
    assert stats["total"] == 529
    assert stats["pct"] == round(100 * 2 / 529, 2)


def test_retrieval_stats_ignores_non_md_and_header_lines():
    ai = AIMessage(content="", tool_calls=[{"name": "grep_concepts", "args": {}, "id": "1"}])
    grep = ToolMessage(name="grep_concepts", tool_call_id="1",
                       content="3 matches\ndoc/a.md:1: x\ndoc/a.md:2: y\n… (+1 more; refine the regex to narrow)")
    stats = ws.retrieval_stats([ai, grep], total_concepts=10)
    assert stats["pulled"] == 1  # only doc/a.md; header + "(+N more)" lines ignored


def test_retrieval_stats_excludes_reserved_files():
    """A grep that matches a real concept AND a reserved file (e.g. doc/index.md) must
    count only the non-reserved one.  pulled must NOT exceed total (which count_concepts
    also excludes reserved files from)."""
    ai = AIMessage(content="", tool_calls=[
        {"name": "grep_concepts", "args": {"regex": "title"}, "id": "1"},
    ])
    # grep_concepts result: one real concept + one reserved index.md
    grep = ToolMessage(name="grep_concepts", tool_call_id="1",
                       content="2 matches\ndoc/figures/page-0001.md:1: title: Page 1\ndoc/index.md:1: title: Doc")
    stats = ws.retrieval_stats([ai, grep], total_concepts=5)
    assert stats["pulled"] == 1   # only doc/figures/page-0001.md; doc/index.md excluded
    assert stats["pulled"] <= stats["total"]


def test_build_doc_writes_retrieval_index_sidecar(tmp_path, monkeypatch):
    # Stub the heavy passes so the test is fast + offline; only the index wiring is under test.
    from offline_rag.okf.okf import Concept

    monkeypatch.setattr(ws.extract, "extract_page_texts",
                        lambda p: ["Gesamtlänge 2390 mm", "Schlaufe unter der Sitzbank"])
    monkeypatch.setattr(ws.extract, "figure_page_indices", lambda *a, **k: [])
    monkeypatch.setattr(ws.bh, "build", lambda md, product=None: [
        Concept(type="product", path="product/d.md", title="D"),
        Concept(type="section", path="sections/s1.md", title="Maße",
                body="Gesamtlänge 2390 mm", extra={"index": 1})])
    monkeypatch.setattr(ws.v, "figure_concepts", lambda *a, **k: [])
    monkeypatch.setattr(ws.tbl, "table_concepts", lambda *a, **k: [])

    root = tmp_path / "ws"
    ws.build_doc_into_workspace("d", b"%PDF-1.4 fake", root)

    meta = ws.doc_meta(root, "d")
    assert "retrieval_index" in meta
    paths = [e["path"] for e in meta["retrieval_index"]]
    assert "sections/s1.md" in paths
    sec = next(e for e in meta["retrieval_index"] if e["path"] == "sections/s1.md")
    assert "gesamtlänge" in sec["terms"]


def test_concepts_touched_ordered_deduped_excludes_reserved():
    ai = AIMessage(content="", tool_calls=[
        {"name": "grep_concepts", "args": {"regex": "x"}, "id": "1"},
        {"name": "read_concept", "args": {"path": "doc/pages/page-005.md"}, "id": "2"},
    ])
    grep = ToolMessage(name="grep_concepts", tool_call_id="1", content=(
        "3 matches\n"
        "doc/figures/page-0399.md:12: a\n"
        "doc/index.md:1: b\n"            # reserved → excluded
        "doc/figures/page-0399.md:13: c\n"  # dup → deduped
    ))
    touched = ws.concepts_touched([ai, grep])
    # order = first appearance across the message stream; reserved excluded; deduped
    assert touched == ["doc/figures/page-0399.md", "doc/pages/page-005.md"]


def test_concepts_touched_parses_find_relevant_concepts():
    messages = [
        HumanMessage(content="wie lang?"),
        AIMessage(content="", tool_calls=[
            {"name": "find_relevant_concepts", "args": {"query": "länge"}, "id": "f1"}]),
        ToolMessage(
            content=("1 relevante Konzepte:\n"
                     "mydoc/tables/dim.md (table) — Modellabmessungen\n"
                     "  | Gesamtlänge | 2390 mm |"),
            tool_call_id="f1", name="find_relevant_concepts"),
        AIMessage(content="2390 mm."),
    ]
    touched = ws.concepts_touched(messages)
    assert "mydoc/tables/dim.md" in touched
    # the indented snippet line must NOT be mistaken for a path
    assert not any(t.startswith("|") for t in touched)


def test_synth_instruction_directs_answer_found():
    s = _synth_instruction("Welches Öl?")
    assert "GEFUNDEN: ja" in s and "GEFUNDEN: nein" in s


def test_synth_instruction_includes_model_code_hint():
    # The _MODEL_CODE_HINT layer must be present in every synthesis instruction so the model
    # treats OCR garble variants ("fxstd/1") as identical to the canonical spelling ("fxstdi").
    s = _synth_instruction("Zeig mir ein Foto einer FXSTDI").lower()
    assert "fxstdi" in s, "_MODEL_CODE_HINT must mention the canonical code spelling"
    assert "fxstd/1" in s, "_MODEL_CODE_HINT must mention the OCR-garbled variant"


def test_build_writes_cross_links_and_clean_frontmatter(tmp_path, monkeypatch):
    from offline_rag.okf.okf import Concept
    # Stub the heavy pieces: text build returns a section that cites Abbildung 8; one figure.
    monkeypatch.setattr(ws.ri, "build", lambda *a, **k: [])
    monkeypatch.setattr(ws.extract, "extract_page_texts", lambda p: ["Siehe Abbildung 8."])
    monkeypatch.setattr(ws.bh, "build", lambda md, product: [
        Concept(type="product", path="product/doc.md", title="Doc", body="x"),
        Concept(type="section", path="sections/s1.md", title="Bedienung",
                body="Siehe Abbildung 8.", extra={"index": 1}, links=["/product/doc.md"])])
    monkeypatch.setattr(ws.extract, "figure_page_indices", lambda *a, **k: [0])
    monkeypatch.setattr(ws.v, "figure_concepts", lambda *a, **k: [
        Concept(type="figure", path="figures/page-0000-00.md", title="Abbildung 8. Ansicht",
                body="img", extra={"page": 0, "region": 0})])
    monkeypatch.setattr(ws.tbl, "table_concepts", lambda *a, **k: [])

    ws.build_doc_into_workspace("doc", b"%PDF-1.4", tmp_path)
    sec = (tmp_path / "doc" / "sections" / "s1.md").read_text()
    fig = (tmp_path / "doc" / "figures" / "page-0000-00.md").read_text()
    assert "[[doc/figures/page-0000-00|" in sec    # section → figure callout link (Obsidian)
    assert "[[doc/sections/s1|" in fig             # figure → section back-link (Obsidian)
    # generic frontmatter: no non-reserved field leaked into either .md
    for md in (sec, fig):
        head = md.split("---", 2)[1]
        assert "page:" not in head and "region:" not in head and "index:" not in head and "tier:" not in head


import io
from PIL import Image as _Image
from offline_rag.okf import photos as _photos


def _photo_pdf_bytes(n=2):
    pages = []
    for i in range(n):
        buf = io.BytesIO()
        _Image.new("RGB", (600, 800), (40 + i * 30, 90, 160)).save(buf, format="PNG")
        pages.append(buf.getvalue())
    return _photos.assemble_pdf(pages)


def test_image_only_build_enriches_product_concept_with_topic(monkeypatch, tmp_path):
    from offline_rag.okf import workspace as ws
    from offline_rag.okf import vision
    # Stub the VLM so the build is offline; each page "transcribes" to topical text. An image-only
    # (photo) doc now routes its figure pages to transcribe_handwriting (Qwen), not describe_page.
    monkeypatch.setattr(vision, "transcribe_handwriting",
                        lambda png: "Tagesablauf im tropischen Regenwald, Grafik M3.")
    # Stub the topic call (offline) — returns a clear topic.
    monkeypatch.setattr(ws.topic, "derive_topic",
                        lambda trans: {"title": "Tageszeitenklima in den Tropen",
                                       "summary": "Tagesverlauf in den inneren Tropen."})
    root = tmp_path / "wsroot"
    root.mkdir()
    ws.build_doc_into_workspace("aufnahme-260627-1212", _photo_pdf_bytes(2), root)
    meta = _json.loads((root / "aufnahme-260627-1212" / ".okf-doc.json").read_text())
    assert meta.get("title") == "Tageszeitenklima in den Tropen"
    assert "Tropen" in (meta.get("topic_summary") or "")
    # the product concept body now carries the topic, not "0 records"
    prod = (root / "aufnahme-260627-1212" / "product" / "aufnahme-260627-1212.md").read_text()
    assert "Tageszeitenklima in den Tropen" in prod
