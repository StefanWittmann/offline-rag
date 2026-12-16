from offline_rag.okf import build_hybrid as bh


_PROSE = """BEDIENUNGSANLEITUNG 2024
701 Supermoto

1 Sicherheit
Trage immer einen Helm.

2 Reifen
Reifendruck vorne 2,0 bar, hinten 2,2 bar.

3 Wartung
Ölwechsel alle 8.000 km.
"""


def test_split_by_headings_finds_numbered_sections():
    segs = bh.split_by_headings(_PROSE)
    assert len(segs) == 3


def test_build_sections_emits_one_concept_per_heading_plus_product():
    concepts = bh.build_sections(_PROSE, bh.split_by_headings(_PROSE), "doc")
    sections = [c for c in concepts if c.type == "section"]
    products = [c for c in concepts if c.type == "product"]
    assert len(sections) == 3 and len(products) == 1
    # identity (cover) folded into the product overview
    assert "701 Supermoto" in products[0].body
    # the real value survives in its section body (the anti-"keine Angabe" property)
    assert any("2,2 bar" in c.body for c in sections)


def test_bound_segments_splits_oversized_keeps_small():
    # Generic size-bound: a section larger than max_chars (heading detection missed interior
    # structure) is split at line boundaries; small sections are untouched; nothing is unbounded.
    small = "short section\nwith two lines"
    big = "\n".join(f"line {i} with some content here" for i in range(1000))
    out = bh._bound_segments([small, big], max_chars=500)
    assert small in out                                  # small one untouched
    assert all(len(s) <= 500 for s in out)               # every chunk bounded
    assert len(out) > 2                                  # the big one got split into many
    # a single giant line (no newlines) is hard-split, never left unbounded
    assert all(len(s) <= 500 for s in bh._bound_segments(["x" * 20000], max_chars=500))


def test_is_record_doc_uniformity_gate_rejects_outlier(monkeypatch):
    # Generic gate: ≥N records AND no single record dominates. A prose doc mis-detected as records
    # lumps the bulk into one giant record → rejected. (Monkeypatch bd internals to control the
    # split shape deterministically, independent of pattern inference.)
    from offline_rag.okf import build_deterministic as bd
    monkeypatch.setattr(bd, "_preprocess", lambda md: md)
    monkeypatch.setattr(bd, "infer_entry_patterns", lambda md: ["^X"])   # a real (non-fallback) pattern
    monkeypatch.setattr(bd, "_dedup", lambda segs: segs)
    doc = "x" * 1000
    monkeypatch.setattr(bd, "split_entries", lambda md, p: ["x" * 90] * 10)      # uniform: max 9%
    assert bh.is_record_doc(doc) is True
    monkeypatch.setattr(bd, "split_entries", lambda md, p: ["x" * 30] * 9 + ["x" * 500])  # 1 record = 50%
    assert bh.is_record_doc(doc) is False
