from offline_rag.okf import build_hybrid as bh


def test_prose_doc_routes_to_sections_not_segmenter():
    prose = "EINLEITUNG\nText.\n\n1 Sicherheit\nHelm.\n\n2 Reifen\n2,2 bar.\n\n3 Wartung\n8.000 km.\n\n4 Ende\nFertig.\n\n5 Anhang\nX.\n\n6 Index\nY."
    concepts = bh.build(prose, product="doc")
    assert any(c.type == "section" for c in concepts)
    assert not any(c.type == "release" for c in concepts)


def test_residual_uses_robust_split_no_crash_on_structureless():
    concepts = bh.build("just one paragraph with no headings and no records at all.", product="doc")
    # degrades to a single whole-doc concept, never crashes / never 0 records
    assert len([c for c in concepts if c.type != "product"]) >= 1
