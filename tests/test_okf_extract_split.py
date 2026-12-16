# agent/tests/test_okf_extract_split.py
from offline_rag.okf import extract


def _w(text, x0, top):
    return {"text": text, "x0": x0, "x1": x0 + 6 * len(text), "top": top, "bottom": top + 10}


def test_split_at_interior_heading_splits_two_sections():
    # region 60..700; "6.11 …" at y=75 is the region's OWN heading, "6.12 …" at y=552 is interior.
    words = [
        _w("6.11", 44, 75), _w("Kontrollleuchtenübersicht", 90, 75),
        _w("6.12", 44, 552), _w("Sitzbankentriegelung", 90, 552),
        _w("Die", 44, 580), _w("Schlaufe", 70, 580),
    ]
    subs = extract.split_region_at_headings(words, (43.65, 60.0, 502.0, 700.0))
    assert len(subs) == 2
    (b0, h0), (b1, h1) = subs
    assert (b0[1], b0[3]) == (60.0, 552.0)            # top sub spans 60..552 (6.11)
    assert (b1[1], b1[3]) == (552.0, 700.0)           # bottom sub spans 552..700 (6.12)
    assert h0.startswith("6.11") and h1.startswith("6.12")


def test_single_heading_does_not_split():
    words = [_w("6.12", 44, 75), _w("Sitzbankentriegelung", 90, 75), _w("Die", 44, 120)]
    subs = extract.split_region_at_headings(words, (40.0, 60.0, 500.0, 700.0))
    assert subs == [((40.0, 60.0, 500.0, 700.0), None)]   # one heading → no split, normal path


def test_sliver_split_is_suppressed():
    # two headings but the second is only 20pt below the top → sub-region too short → no split.
    words = [_w("6.11", 44, 65), _w("A", 90, 65), _w("6.12", 44, 85), _w("B", 90, 85)]
    subs = extract.split_region_at_headings(words, (40.0, 60.0, 500.0, 700.0), min_sub_h=40.0)
    assert subs == [((40.0, 60.0, 500.0, 700.0), None)]

def test_extend_bbox_to_text_columns_includes_side_text():
    # A figure region on the right with an instruction text column to its LEFT at the same
    # vertical band → the bbox grows left to include it (the "left texts missing" crop bug on
    # the Multistrada oil page). Vertical extent stays unchanged (the per-section split stays tight).
    words = [
        _w("Kontrolle", 31, 40), _w("des", 31, 55), _w("Kuehlfluessigkeitsstands", 31, 70),
        _w("Diagramm", 200, 50),  # text already inside the region
    ]
    bbox = (162.0, 23.0, 441.0, 307.0)          # detected image region (right ~63%)
    ext = extract._extend_bbox_to_text_columns(bbox, words)
    assert ext[0] <= 31, f"left edge must extend to the side text column, got x0={ext[0]}"
    assert ext[1] == bbox[1] and ext[3] == bbox[3], "vertical extent must be unchanged"


def test_extend_bbox_to_text_columns_ignores_out_of_band_text():
    # Text far ABOVE/BELOW the region's vertical band must NOT pull the bbox out (keeps crops tight).
    words = [_w("weit-oben", 10, 0), _w("weit-unten", 10, 600)]
    bbox = (200.0, 300.0, 400.0, 350.0)
    ext = extract._extend_bbox_to_text_columns(bbox, words)
    assert ext == bbox, f"out-of-band text must not extend the bbox, got {ext}"
