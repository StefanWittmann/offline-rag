from offline_rag.okf import identity


def test_detect_toc_region_finds_dotleader_block():
    md = "Cover\n\n1 Intro .......... 3\n2 Setup .......... 5\n3 Use .......... 7\n4 End .......... 9\n\nBody text"
    span = identity.detect_toc_region(md)
    assert span is not None and span[0] < span[1]


def test_title_page_text_keeps_cover_before_toc():
    md = "BEDIENUNGSANLEITUNG 2024\n701 Supermoto\n\n1 Intro .......... 3\n2 X .......... 5\n3 Y .......... 7\n4 Z .......... 9"
    tp = identity.title_page_text(md, first_section_line=0)
    assert "701 Supermoto" in tp and "...." not in tp


def test_overview_title_joins_two_short_cover_lines():
    assert identity.overview_title("BEDIENUNGSANLEITUNG 2024\n701 Supermoto", "doc") == "BEDIENUNGSANLEITUNG 2024 — 701 Supermoto"
