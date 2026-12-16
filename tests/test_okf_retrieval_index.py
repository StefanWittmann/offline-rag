# agent/tests/test_okf_retrieval_index.py
from offline_rag.okf import retrieval_index as ri


def test_tokenize_lowercases_and_drops_stopwords_and_pure_numbers():
    toks = ri.tokenize("Die Gesamtlänge beträgt 2301 und der Reifendruck")
    assert "gesamtlänge" in toks
    assert "reifendruck" in toks
    assert "die" not in toks          # stop-word
    assert "der" not in toks          # stop-word
    assert "2301" not in toks         # pure number = noise


def test_tokenize_keeps_unit_tokens_and_drops_short_noise():
    toks = ri.tokenize("Breite 905 mm, Höhe 1 m")
    assert "breite" in toks
    assert "mm" in toks               # unit kept despite len 2
    assert "höhe" in toks
    assert "1" not in toks


def test_tokenize_handles_empty_and_none():
    assert ri.tokenize("") == set()
    assert ri.tokenize(None) == set()


from offline_rag.okf.okf import Concept


def _table_concept():
    return Concept(type="table", path="tables/p0024-00-modellabmessungen.md",
                   title="Modellabmessungen",
                   body="| Gesamtlänge | 2390 mm |\n| Gesamtbreite | 905 mm |\n"
                        "**Modell-Spalten (Vision):** FXST/A · FXSTD/B")


def _figure_concept():
    return Concept(type="figure", path="figures/page-0040-00.md",
                   title="Abbildung 1", description="Sitzbank",
                   body="Eine Skizze der Sitzbank.\n\n![Seite 40](doc/images/page-0040-00.png)",
                   extra={"page": 40})


def _section_on_page_40():
    return "Zum Entriegeln die Schlaufe unter der Sitzbank ziehen."


def test_build_indexes_table_terms_from_body():
    entries = ri.build([_table_concept()])
    e = next(x for x in entries if x["type"] == "table")
    assert e["path"] == "tables/p0024-00-modellabmessungen.md"
    assert "modellabmessungen" in e["terms"]
    assert "gesamtlänge" in e["terms"]
    assert "mm" in e["terms"]


def test_build_indexes_figure_with_page_adjacency():
    page_texts = [""] * 41
    page_texts[40] = _section_on_page_40()
    entries = ri.build([_figure_concept()], page_texts=page_texts)
    e = next(x for x in entries if x["type"] == "figure")
    assert e["page"] == 40
    assert "sitzbank" in e["terms"]                 # from the figure's OWN body/description
    assert "schlaufe" in e.get("page_terms", [])    # inherited page text → separate (weaker) field
    assert "schlaufe" not in e["terms"]             # NOT mixed into own-content terms


def test_build_skips_product_and_caps_terms():
    big_body = " ".join(f"wort{i}" for i in range(100))
    concepts = [Concept(type="product", path="product/x.md", title="X", body="ignored"),
                Concept(type="section", path="sections/s1.md", title="S", body=big_body)]
    entries = ri.build(concepts)
    assert all(e["type"] != "product" for e in entries)
    assert len(entries[0]["terms"]) <= ri._MAX_TERMS_PER_CONCEPT


def _entries():
    return [
        {"path": "doc/tables/dim.md", "type": "table", "title": "Modellabmessungen",
         "page": 24, "terms": ["modellabmessungen", "gesamtlänge", "gesamtbreite", "mm"]},
        {"path": "doc/sections/s1.md", "type": "section", "title": "Sicherheit",
         "page": None, "terms": ["sicherheit", "schutzkleidung", "länge"]},
        {"path": "doc/figures/seat.md", "type": "figure", "title": "Abbildung 1",
         "page": 40, "terms": ["schlaufe", "sitzbank"]},
    ]


def test_search_ranks_by_distinct_term_matches():
    hits = ri.search(_entries(), "schlaufe sitzbank", top_k=5)
    assert hits[0]["path"] == "doc/figures/seat.md"   # the only entry matching both query words
    assert hits[0]["score"] > 0


def test_search_substring_fallback_matches_compound():
    # query "länge" matches "gesamtlänge" via the len>=4 substring fallback
    hits = ri.search(_entries(), "länge breite", top_k=5)
    assert hits[0]["path"] == "doc/tables/dim.md"


def test_search_type_boost_prefers_table_for_spec_words():
    # both the table and the section contain "länge"; the spec-word boost lifts the table
    hits = ri.search(_entries(), "länge", top_k=5)
    assert hits[0]["type"] == "table"
    assert hits[0]["path"] == "doc/tables/dim.md"


def test_search_drops_zero_score_and_caps_top_k():
    hits = ri.search(_entries(), "völlig fremdes wort", top_k=5)
    assert hits == []
    # top_k actually caps the result count
    hits = ri.search(_entries(), "schlaufe", top_k=1)
    assert len(hits) == 1


def test_tokenize_drops_decimal_and_comma_numbers():
    # Unit-conversion noise (e.g. "90.59 in") and comma-decimals ("12,5") flooded a dimension
    # figure's term set and evicted real words under the per-concept cap — drop them.
    toks = ri.tokenize("Länge 2301 mm (90.59 in) 12,5")
    assert "länge" in toks
    assert "mm" in toks                # unit kept
    assert "2301" not in toks
    assert "90.59" not in toks
    assert "12,5" not in toks


def test_match_count_umlaut_folds_inflection():
    # Generic German inflection tolerance: a query word meets a term that differs only by an
    # umlaut/ß ('lange' vs 'länge', 'grosse' vs 'größe'). No domain word list.
    assert ri._match_count({"lange"}, {"länge"}) == 1
    assert ri._match_count({"breit"}, {"breite"}) == 1
    assert ri._match_count({"grosse"}, {"größe"}) == 1
    assert ri._match_count({"völlig", "fremd"}, {"länge"}) == 0


def test_search_weights_own_terms_above_inherited_page_terms():
    # Generic: a figure that matches a query word only via INHERITED page text must rank below one
    # that matches via its OWN content (the authoritative concept, not one merely sitting near it).
    entries = [
        {"path": "doc/figures/own.md", "type": "figure", "title": "x", "terms": ["radstand"]},
        {"path": "doc/figures/page.md", "type": "figure", "title": "y", "terms": [],
         "page_terms": ["radstand"]},
    ]
    hits = ri.search(entries, "radstand", top_k=2)
    assert hits[0]["path"] == "doc/figures/own.md"
    assert hits[0]["score"] > hits[1]["score"]


def test_decompound_motoroel():
    t = ri.tokenize("Welches Motoröl wird empfohlen?")
    assert "öl" in t and "motor" in t and "motoröl" in t


def test_keeps_short_oil_stem_from_compound():
    assert "öl" in ri.tokenize("Ölsorte")
    assert "öl" in ri.tokenize("Ölfilterwechsel")


def test_plain_short_stopword_still_dropped():
    # a non-stem 2-char token stays dropped (no regression)
    assert "ab" not in ri.tokenize("ab cd")


def test_normalize_code_folds_ocr_variants():
    assert ri._normalize_code("fxstd/i") == ri._normalize_code("fxstd/1") \
        == ri._normalize_code("fxstdi")
    assert ri._normalize_code("fxstd/i") is not None


def test_normalize_code_keeps_variants_distinct():
    # /I and /A are different model variants — must NOT collapse together.
    assert ri._normalize_code("fxstd/i") != ri._normalize_code("fxstd/a")


def test_normalize_code_ignores_ordinary_words():
    assert ri._normalize_code("seitenansicht") is None
    assert ri._normalize_code("sitzbank") is None


def test_search_matches_query_code_to_garbled_caption_code():
    entries = [
        {"path": "doc/figures/photo.md", "type": "figure", "title": "Linke Seitenansicht",
         "page": 20, "terms": ["fxstd/1", "softail", "deuce", "seitenansicht"]},
    ]
    hits = ri.search(entries, "FXSTDI", top_k=3)
    assert hits and hits[0]["path"] == "doc/figures/photo.md"   # matched despite the /1 garble


def test_build_keeps_caption_terms_past_the_cap():
    big_body = " ".join(f"bauteil{i}" for i in range(80))   # floods the 40-term budget
    c = Concept(type="figure", path="figures/page-0020-00.md",
                title="Abbildung 8. Softail Deuce FXSTD/I Linke Seitenansicht",
                body=big_body, extra={"page": 20})
    entries = ri.build([c])
    terms = entries[0]["terms"]
    assert len(terms) <= ri._MAX_TERMS_PER_CONCEPT
    assert "softail" in terms                # caption keyword survives the cap
    assert "seitenansicht" in terms


def test_figure_kind_classifies_photo_table_diagram():
    assert ri._figure_kind("Abbildung 8. Softail Deuce FXSTD/I Linke Seitenansicht", "x") == "photo"
    assert ri._figure_kind("Abbildung 12. ABMESSUNGEN", "| TEIL | FXST/I |\n| --- | --- |") == "table"
    assert ri._figure_kind("Abbildung 1. Fahrgestellnummer", "1 HD1 BRY ...") == "diagram"


def test_build_tags_figure_kind():
    c = Concept(type="figure", path="figures/page-0020-00.md",
                title="Abbildung 8. Softail Deuce FXSTD/I Linke Seitenansicht",
                body="bike", extra={"page": 20})
    e = ri.build([c])[0]
    assert e["figure_kind"] == "photo"


def test_search_prefers_photo_over_diagram_and_table_for_image_intent():
    entries = [
        {"path": "doc/figures/photo.md", "type": "figure", "figure_kind": "photo",
         "title": "Seitenansicht", "page": 20, "terms": ["fxstd/1", "seitenansicht"]},
        {"path": "doc/figures/vin.md", "type": "figure", "figure_kind": "diagram",
         "title": "Fahrgestellnummer", "page": 16, "terms": ["fxstdi", "fahrgestellnummer"]},
        {"path": "doc/figures/dims.md", "type": "figure", "figure_kind": "table",
         "title": "Abmessungen", "page": 24, "terms": ["fxstd/i", "gesamtlänge"]},
    ]
    hits = ri.search(entries, "Zeig mir ein Foto einer FXSTDI", top_k=3)
    assert hits[0]["path"] == "doc/figures/photo.md"     # photo beats the VIN diagram + dims table


def test_search_defaults_missing_figure_kind_to_diagram():
    # an old-bundle figure entry without figure_kind must still get the DIAGRAM image boost (not
    # photo/table). Assert the boost DELTA (== _TYPE_BOOST) so the test is robust to the IDF base.
    entries = [{"path": "d/figures/f.md", "type": "figure", "title": "Abb 1",
                "page": 1, "terms": ["sitzbank"]}]
    no_img = ri.search(entries, "sitzbank", top_k=1)[0]["score"]
    with_img = ri.search(entries, "bild der sitzbank", top_k=1)[0]["score"]
    assert with_img - no_img == ri._TYPE_BOOST


def test_normalize_code_seven_char_boundary():
    # 7-char all-alpha token (canonical model code length) returns itself — non-None passthrough.
    # 8-char all-alpha token (compound word territory) returns None — the boundary that keeps
    # "fxstdi" (6 chars) while rejecting "sitzbank" (8) or "softail" (7 → returns itself).
    assert ri._normalize_code("softail") == "softail"    # 7 chars → passthrough (non-None)
    assert ri._normalize_code("sitzbank") is None        # 8 chars → rejected


def test_ri_build_stores_a_tagged_section_page():
    c = Concept(type="section", path="sections/s.md", title="Sitzbank", description="d",
                tags=["section"], timestamp="t", body="6.12 SITZBANK\nDie Schlaufe",
                extra={"index": 1, "page": 19})
    idx = ri.build([c], page_texts=["x"])
    entry = next(e for e in idx if e["path"] == "sections/s.md")
    assert entry["page"] == 19      # ri.build reads extra["page"] type-agnostically (no change needed)


def test_search_idf_prefers_rare_term_over_common():
    # A hit on a RARE term (in 1 of N concepts: 'radstand') must outweigh a hit on a COMMON one
    # ('motorrad', in every concept) — so the authoritative concept beats the Allerweltstreffer.
    entries = [{"path": "d/rare.md", "type": "section", "title": "x",
                "terms": ["motorrad", "radstand"]}]
    entries += [{"path": f"d/c{i}.md", "type": "section", "title": "y", "terms": ["motorrad"]}
                for i in range(10)]
    hits = ri.search(entries, "radstand motorrad", top_k=3)
    assert hits[0]["path"] == "d/rare.md"
    assert hits[0]["score"] > hits[1]["score"]


def test_tokenize_decompounds_dimension_stems():
    # A query compound ("Sitzhöhe") must meet the doc's compound ("Sattelhöhe") via the shared
    # stem, and the extracted stem is what marks the question as a spec question (_SPEC_WORDS).
    assert "höhe" in ri.tokenize("Wie hoch ist die Sitzhöhe der FXSTDI?")
    assert "länge" in ri.tokenize("Gesamtlänge")
    assert "breite" in ri.tokenize("Gesamtbreite")


def test_long_section_terms_survive_cap():
    # The OM Serviceplan (136 distinct terms) was cut at the old 40-term cap: the alphabetical
    # body-term fill evicted everything past ~'g' — including öl/wechsel/motoröl — so
    # "Ölwechsel-Intervall" match_count was 0 and the concept unreachable.
    filler = " ".join(f"begriff{i:03d}" for i in range(120))
    c = Concept(type="section", path="sections/serviceplan.md", title="10.2 Serviceplan",
                body=f"{filler} Motoröl und Ölfilter wechseln alle 10.000 km")
    entry = next(e for e in ri.build([c]) if e["path"] == "sections/serviceplan.md")
    assert "öl" in entry["terms"]
    assert "wechsel" in entry["terms"]
    assert "motoröl" in entry["terms"]


def test_is_index_like_detects_leader_dot_pages():
    index_body = "INDEX\n" + "\n".join(
        f"Stichwort{i} . . . . . . . . . . . {i}" for i in range(12))
    assert ri._is_index_like(index_body)
    prose = "Die Sitzbank hat eine Schlaufe.\n" * 20 + "Fortsetzung . . . siehe Seite 3\n"
    assert not ri._is_index_like(prose)          # a single leader-dot line is not an index
    assert not ri._is_index_like("")


def test_build_skips_index_like_pages():
    # A stichwort/TOC page surface-matches almost any query with high idf credit but answers
    # nothing — it must not occupy anchor slots (seen: OM "INDEX", Harley "G - A").
    index_body = "G - A\n" + "\n".join(
        f"Begriff{i} . . . . . . . . . . . . G-{i}" for i in range(12))
    concepts = [Concept(type="section", path="sections/index.md", title="INDEX", body=index_body),
                Concept(type="section", path="sections/s1.md", title="S", body="Echter Inhalt.")]
    entries = ri.build(concepts)
    assert [e["path"] for e in entries] == ["sections/s1.md"]


def test_tokenize_unit_aliases_adjectives_and_synonyms():
    assert "km" in ri.tokenize("Alle wie viel Kilometer ist der Ölwechsel fällig?")
    assert "länge" in ri.tokenize("Wie lang ist das Motorrad?")
    assert "sozius" in ri.tokenize("Reifendruck mit Beifahrer?")
    assert "reifendruck" in ri.tokenize("Welcher Luftdruck?")


def test_build_copies_table_kind():
    c = Concept(type="table", path="tables/p0045.md", title="Tabelle (Seite 45)",
                body="x", extra={"page": 45, "table_kind": "schedule"})
    entry = next(e for e in ri.build([c]) if e["path"] == "tables/p0045.md")
    assert entry["table_kind"] == "schedule"


def test_schedule_question_partitions_plan_concepts_first():
    # The how-to/spec sections genuinely overlap MORE lexically with "Wann muss das Motoröl
    # gewechselt werden?" — the schedule intent must be decisive (partition), not additive.
    entries = [
        {"path": "d/sections/howto.md", "type": "section", "title": "18.3 Motoröl wechseln",
         "terms": ["motoröl", "öl", "wechseln", "wechsel", "ölfilter", "ölablassschraube"]},
        {"path": "d/sections/plan.md", "type": "section", "title": "10.2 Serviceplan",
         "terms": ["serviceplan", "motoröl", "öl", "wechseln", "wechsel"]},
        {"path": "d/tables/plan-grid.md", "type": "table", "title": "Tabelle (Seite 45)",
         "table_kind": "schedule", "terms": ["motoröl", "öl", "wechseln", "wechsel"]},
    ]
    hits = ri.search(entries, "Wann muss das Motoröl gewechselt werden?", top_k=3)
    assert {hits[0]["path"], hits[1]["path"]} == {"d/sections/plan.md", "d/tables/plan-grid.md"}


def test_dimension_question_partitions_umbrella_concept_first():
    entries = [
        {"path": "d/figures/topcase.md", "type": "figure", "title": "Abb. 36",
         "terms": ["topcase", "motorrad", "koffer", "gepäck"]},
        {"path": "d/figures/masse.md", "type": "figure", "title": "Maße",
         "terms": ["maße", "motorrad", "länge", "radstand"]},
    ]
    hits = ri.search(entries, "Wie lang ist das Motorrad ohne Topcase?", top_k=2)
    assert hits[0]["path"] == "d/figures/masse.md"


def test_non_intent_question_ranking_unchanged_by_partitions():
    entries = [
        {"path": "d/sections/a.md", "type": "section", "title": "10.2 Serviceplan",
         "terms": ["serviceplan"]},
        {"path": "d/sections/b.md", "type": "section", "title": "Bremsen",
         "terms": ["bremsflüssigkeit", "brems"]},
    ]
    hits = ri.search(entries, "Welche Bremsflüssigkeit?", top_k=2)
    assert hits[0]["path"] == "d/sections/b.md"
