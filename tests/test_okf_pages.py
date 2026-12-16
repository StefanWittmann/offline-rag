# agent/tests/test_okf_pages.py
from offline_rag.okf import pages


def test_page_offsets_three_pages():
    # "aa"(0-1) sep(2-3) "bbb"(4-6) sep(7-8) "c"(9) → starts at 0, 4, 9
    assert pages.page_offsets(["aa", "bbb", "c"]) == [0, 4, 9]


def test_page_offsets_empty():
    assert pages.page_offsets([]) == []


def test_page_for_offset_boundaries():
    offs = pages.page_offsets(["aa", "bbb", "c"])  # [0, 4, 9]
    assert pages.page_for_offset(offs, 0) == 0
    assert pages.page_for_offset(offs, 3) == 0    # inside the separator after page 0 → page 0
    assert pages.page_for_offset(offs, 4) == 1
    assert pages.page_for_offset(offs, 8) == 1
    assert pages.page_for_offset(offs, 9) == 2
    assert pages.page_for_offset(offs, 100) == 2  # past the end → last page
    assert pages.page_for_offset([], 5) == 0      # empty → 0


from offline_rag.okf.okf import Concept


def test_tag_concept_pages_tags_section_to_its_page():
    page_texts = ["Deckblatt Husqvarna 701", "1 EINLEITUNG\nText eins", "6.12 SITZBANK\nDie Schlaufe"]
    joined = "\n\n".join(page_texts)
    overview = Concept(type="product", path="product/d.md", title="d", body="# d")
    s1 = Concept(type="section", path="sections/s1.md", title="EINLEITUNG", body="1 EINLEITUNG\nText eins")
    s2 = Concept(type="section", path="sections/s2.md", title="SITZBANK", body="6.12 SITZBANK\nDie Schlaufe")
    pages.tag_concept_pages([overview, s1, s2], page_texts, joined)
    assert "page" not in overview.extra      # the product overview stays page-less
    assert s1.extra["page"] == 1             # "1 EINLEITUNG" is on PDF page index 1
    assert s2.extra["page"] == 2             # "6.12 SITZBANK" on page index 2


def test_tag_concept_pages_skips_unlocatable_body():
    page_texts = ["page zero text", "page one text"]
    joined = "\n\n".join(page_texts)
    c = Concept(type="section", path="sections/x.md", title="x", body="totally absent body")
    pages.tag_concept_pages([c], page_texts, joined)
    assert "page" not in c.extra             # not found → left untagged, no crash
