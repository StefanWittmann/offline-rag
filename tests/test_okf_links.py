# agent/tests/test_okf_links.py
from offline_rag.okf import links
from offline_rag.okf.okf import Concept, Link, dump_frontmatter, load_bundle, resolve_links, write_bundle


def _fig(num_title, path):
    return Concept(type="figure", path=path, title=num_title, body="img")


def test_figure_number_map_from_titles():
    cs = [_fig("Abbildung 8. Softail Deuce (FXSTD/1) - Linke Seitenansicht", "figures/page-0020-00.md"),
          _fig("Abb. 16 Zünd-/Lichtschalter", "figures/page-0030-00.md"),
          _fig("ABMESSUNGEN", "figures/page-0024-00.md")]   # no number → not mapped
    m = links._figure_number_map(cs)
    assert m[8] == "figures/page-0020-00.md"
    assert m[16] == "figures/page-0030-00.md"
    assert 0 not in m and len(m) == 2


def test_normalize_ocr_collapses_softhyphen_and_linesplit():
    assert "elektrischen" in links._normalize_ocr("elek­trischen")   # soft hyphen U+00AD
    assert "Abbildung" in links._normalize_ocr("Abbil-\ndung")            # hyphen + newline split


def test_cited_numbers_ocr_tolerant():
    body = "Siehe Abbildung 16. Den Schalter. Vgl. Abb. 18 und Abbil-\ndung 8."
    assert links._cited_numbers(body) == {16, 18, 8}


def test_cited_numbers_empty_when_none():
    assert links._cited_numbers("Reiner Prosatext ohne Verweise.") == set()


def _sec(title, path, body="", linkto=None):
    return Concept(type="section", path=path, title=title, body=body,
                   links=[linkto] if linkto else [])


def test_add_cross_links_de_orphans_a_cited_figure_bidirectionally():
    fig = _fig("Abbildung 8. Linke Seitenansicht", "figures/page-0020-00.md")
    sec = _sec("Bedienung", "sections/s1.md", body="Siehe Abbildung 8. Der Hebel ...",
               linkto="/product/d.md")
    prod = Concept(type="product", path="product/d.md", title="Mein Doc", body="x",
                   links=["/sections/s1.md"])
    add = [prod, sec, fig]
    links.add_cross_links(add)
    targets = lambda c: {Link.of(l).target for l in c.links}
    assert "/figures/page-0020-00.md" in targets(sec)        # section → figure (callout)
    assert "/sections/s1.md" in targets(fig)                  # figure → section (back-link)
    # existing hub link is preserved AND upgraded to a Link carrying the target title
    sp = next(Link.of(l) for l in sec.links if Link.of(l).target == "/product/d.md")
    assert sp.title == "Mein Doc" and sp.kind
    # product's upgraded link to the section carries a kind and the section's title
    pl = next(Link.of(l) for l in prod.links if Link.of(l).target == "/sections/s1.md")
    assert pl.kind and pl.title == "Bedienung"


def test_add_cross_links_title_match_for_unnumbered_figure():
    fig = _fig("ABMESSUNGEN", "figures/page-0024-00.md")        # no number
    sec = _sec("ABMESSUNGEN", "sections/section-065-abmessungen.md", body="Gesamtlänge ...")
    add = [sec, fig]
    links.add_cross_links(add)
    t = lambda c: {Link.of(l).target for l in c.links}
    assert "/sections/section-065-abmessungen.md" in t(fig)    # figure → section (title-match)
    assert "/figures/page-0024-00.md" in t(sec)                # section → figure


def test_add_cross_links_drops_dangling_and_dedups():
    sec = _sec("S", "sections/s1.md", body="Siehe Abbildung 5. Siehe Abbildung 5 nochmal. Abb. 99.")
    fig = _fig("Abbildung 5. X", "figures/page-0010-00.md")
    add = [sec, fig]
    links.add_cross_links(add)
    fig_targets = [Link.of(l).target for l in sec.links if "/figures/" in Link.of(l).target]
    assert fig_targets == ["/figures/page-0010-00.md"]          # 5 once (dedup); 99 dropped (no concept)


def test_norm_title():
    assert links._norm_title("  ABMESSUNGEN!  ") == links._norm_title("abmessungen")


# ---------------------------------------------------------------------------
# frontmatter / dump / load tests (moved from test_okf_core.py — these four
# do NOT need any document fixture and must always run).
# ---------------------------------------------------------------------------

def test_dump_frontmatter_writes_only_reserved_fields():
    c = Concept(type="figure", path="figures/p.md", title="Abb 8", body="x",
                extra={"page": 20, "region": 0, "index": 3, "tier": 1})
    out = dump_frontmatter(c)
    head = out.split("---", 2)[1]
    assert "type:" in head and "title:" in head
    for leaked in ("page:", "region:", "index:", "tier:"):
        assert leaked not in head, f"{leaked} leaked into frontmatter"


def test_dump_frontmatter_renders_rich_related_for_link():
    c = Concept(type="section", path="sections/s.md", title="S", body="b",
                links=[Link("Abbildung", "Linke Seitenansicht", "/d/figures/p.md")])
    out = dump_frontmatter(c)
    assert "## Related" in out
    assert "- Abbildung: [Linke Seitenansicht](/d/figures/p.md)" in out


def test_dump_frontmatter_renders_bare_string_link():
    c = Concept(type="section", path="sections/s.md", title="S", body="b",
                links=["/d/product/x.md"])
    out = dump_frontmatter(c)
    assert "- [/d/product/x.md](/d/product/x.md)" in out


def test_related_round_trips_targets_through_load_bundle(tmp_path):
    cs = [Concept(type="product", path="product/x.md", title="X", body="b"),
          Concept(type="figure", path="figures/p.md", title="Abb 8", body="img",
                  links=[Link("Erwähnt in", "S", "/product/x.md")])]
    write_bundle(cs, tmp_path / "d", title="d", description="t", method="m")
    loaded = {c.path: c for c in load_bundle(tmp_path / "d")}
    fig = loaded["figures/p.md"]
    assert "/product/x.md" in [Link.of(l).target for l in fig.links]  # target survives
    assert resolve_links(tmp_path / "d") == []                         # no broken links
