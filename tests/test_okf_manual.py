"""Tests for the OM (Husqvarna Bedienungsanleitung) build path and the identity helpers that
were previously in build_manual. The manual segmenter was deleted in Task 6; the OM now
routes through the prose (split_by_headings) path. These tests guard that path."""


from offline_rag.okf import build_hybrid as bh
from offline_rag.okf import identity


# A miniature manual: title page, a TOC with dot-leaders + page numbers (incl. a wrapped
# title), then a body with real headings AND the OM's false-positive traps — a model number
# ("701 Supermoto"), a postal code ("5230 Mattighofen"), and a numbered LIST inside a section.
SYNTH_MANUAL = """BEDIENUNGSANLEITUNG 2024
701 Supermoto
5230 Mattighofen, Österreich

INHALTSVERZEICHNIS
1 DARSTELLUNGSMITTEL .................................. 5
1.1 Verwendete Symbole ............................ 5
2 SICHERHEITSHINWEISE ................................. 6
2.1 Einsatzdefinition -
bestimmungsgemäßer Gebrauch ......... 6
2.2 Fehlgebrauch ....................................... 6
3 FAHRWERK ............................................... 8
3.1 Druckstufendämpfung der Gabel ......... 8

1 DARSTELLUNGSMITTEL
Symbole und Formatierungen werden hier erklärt.
1.1 Verwendete Symbole
Hier stehen die Symbole.
2 SICHERHEITSHINWEISE
701 Supermoto
Sicherheitstext.
2.1 Einsatzdefinition - bestimmungsgemäßer Gebrauch
Folgendes ist verboten:
1 Entfernen oder Außerkraftsetzen jeglicher Einrichtung.
2 Nutzung des Fahrzeugs nach einer Manipulation.
2.2 Fehlgebrauch
Fehlgebrauch wird hier beschrieben.
3 FAHRWERK
5230 Mattighofen
3.1 Druckstufendämpfung der Gabel
So stellst du die Druckstufe ein.
"""


# ---------------------------------------------------------------------------
# identity helpers (formerly re-exported by build_manual)
# ---------------------------------------------------------------------------

def test_detect_toc_region_finds_span():
    span = identity.detect_toc_region(SYNTH_MANUAL)
    assert span is not None
    start, end = span
    lines = SYNTH_MANUAL.splitlines()
    # The span covers the dot-leader TOC lines (contains "DARSTELLUNGSMITTEL .... 5").
    assert any("DARSTELLUNGSMITTEL" in lines[i] and "...." in lines[i].replace(" ", "")
               for i in range(start, end + 1)) or \
           any("DARSTELLUNGSMITTEL" in lines[i] for i in range(start, end + 1))
    # The body heading "1 DARSTELLUNGSMITTEL" (no dot-leader) is AFTER the span.
    body_line = next(i for i, l in enumerate(lines)
                     if l.strip() == "1 DARSTELLUNGSMITTEL")
    assert body_line > end


def test_detect_toc_region_none_without_toc():
    assert identity.detect_toc_region("just some prose\nwith no contents page\nat all") is None


# ---------------------------------------------------------------------------
# split_by_headings: TOC-skip unit test
# ---------------------------------------------------------------------------

def test_split_by_headings_skips_toc_entries():
    """A doc with a TOC block (dot-leader entries) + real body sections:
    split_by_headings must NOT return the dot-leader TOC entries as sections. The
    INHALTSVERZEICHNIS heading line (just before the dot-leaders) may still appear as a
    short segment — the brief explicitly accepts that at this granularity level."""
    result = bh.split_by_headings(SYNTH_MANUAL)
    titles = [seg.splitlines()[0].strip() for seg in result if seg.strip()]
    # Dot-leader TOC entry lines MUST NOT appear as segment headings.
    dot_leader_toc_lines = [
        "1 DARSTELLUNGSMITTEL .................................. 5",
        "1.1 Verwendete Symbole ............................ 5",
        "2 SICHERHEITSHINWEISE ................................. 6",
        "3.1 Druckstufendämpfung der Gabel ......... 8",
    ]
    for toc in dot_leader_toc_lines:
        assert not any(toc in t for t in titles), f"Dot-leader TOC line appeared as section: {toc!r}"
    # Real body headings MUST be present.
    all_titles = " | ".join(titles)
    assert "1 DARSTELLUNGSMITTEL" in all_titles or "SICHERHEITSHINWEISE" in all_titles or \
           "3 FAHRWERK" in all_titles, f"No real body section found; titles={all_titles!r}"
    # The body section for "3.1 Druckstufendämpfung der Gabel" MUST appear (without dot-leaders).
    assert any("Druckstufend" in t for t in titles), "Real body section '3.1' not found"


# ---------------------------------------------------------------------------
# _single_concept last-resort (still in build_hybrid)
# ---------------------------------------------------------------------------

def test_single_concept_last_resort_is_one_concept():
    # A structureless plain-text doc → ONE section concept (whole body) + a product overview,
    # NOT one concept per line.
    concepts = bh._single_concept("Nur Fließtext ohne Struktur.\nNoch eine Zeile.\nUnd noch eine.",
                                  "doc")
    sections = [c for c in concepts if c.type == "section"]
    assert len(sections) == 1
    assert sections[0].body.startswith("Nur Fließtext")
    assert any(c.type == "product" for c in concepts)


# ---------------------------------------------------------------------------
# OM coherence — guards the new prose build path (no manual segmenter)
# ---------------------------------------------------------------------------
