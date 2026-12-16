# agent/app/okf/retrieval_index.py
"""Per-document retrieval index, built once at INGEST (deterministic, no LLM, no network).

Maps each concept to a mined keyword-term set so the chat's find_relevant_concepts tool can
rank concepts by query overlap and return their BODIES — fixing the read-after-grep miss where
the gather hits a frontmatter line and stops. Terms are EXTRACTED from each concept's own text
(cite-source-over-generate), never generated. Best-effort: callers degrade to grep/read on
failure. No vector DB / no embeddings (pdf2okf grep-not-RAG pillar)."""
from __future__ import annotations

import json as _json
import math
import re
from pathlib import Path as _Path

from offline_rag.okf.okf import Concept

_DOC_META = ".okf-doc.json"


def load_workspace_index(root) -> list[dict]:
    """Every doc's sidecar retrieval index, each entry's path prefixed with the doc slug so it is
    workspace-relative. Best-effort: a missing/corrupt sidecar is skipped."""
    out: list[dict] = []
    for sidecar in sorted(_Path(root).glob(f"*/{_DOC_META}")):
        slug = sidecar.parent.name
        try:
            meta = _json.loads(sidecar.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if not isinstance(meta, dict):
            continue
        for e in (meta.get("retrieval_index") or []):
            out.append({**e, "path": f"{slug}/{str(e.get('path', '')).lstrip('/')}"})
    return out

_MIN_TOKEN_LEN = 3
# Units are meaningful even when short — keep them past the length filter.
_UNIT_KEEP = {"mm", "cm", "m", "km", "kg", "kw", "ps", "nm", "l", "bar", "°", "h", "v", "a"}
# Curated compound stems common in a vehicle manual; kept even at len 2 (e.g. "öl") and emitted
# as a constituent when found inside a compound, so a query word ("Motoröl") meets the doc's wording
# ("Ölsorte"/"Ölfilterwechsel"). Keyword-only; no model, no network (grep-not-RAG pillar).
_STEMS = {"öl", "druck", "reifen", "rad", "motor", "brems", "kühl", "luft", "kraftstoff",
          "wechsel", "filter", "zünd", "batterie", "sicherung", "schmier", "tank",
          # Dimension stems: a query compound ("Sitzhöhe") must meet the doc's compound
          # ("Sattelhöhe"/"Gesamthöhe") via the shared stem — and the extracted stem is what
          # lets _SPEC_WORDS recognise the question as a spec question (table boost).
          "höhe", "länge", "breite"}
# Spelled-out units → their symbol, so "Alle wie viel Kilometer …" meets the doc's "10.000 km".
_UNIT_ALIASES = {"kilometer": "km", "kilometern": "km", "liter": "l", "litern": "l",
                 "kilogramm": "kg", "millimeter": "mm", "millimetern": "mm",
                 "zentimeter": "cm", "zentimetern": "cm"}
# Dimension adjectives → the noun the doc tables use ("Wie lang …" → "Länge: 2301 mm").
_ADJ_DIM = {"lang": "länge", "hoch": "höhe", "breit": "breite", "schwer": "gewicht"}
# Curated synonym pairs (symmetric, additive) for manual wording vs everyday wording —
# the same deterministic-alias tool as the grips _BRIDGE_PAIRS, scoped to okf's doc domain.
_SYN_PAIRS: tuple[tuple[str, str], ...] = (
    ("beifahrer", "sozius"),
    ("luftdruck", "reifendruck"),
    ("hinterrad", "hinten"),
    ("vorderrad", "vorne"),
)
_SYNONYMS: dict[str, set[str]] = {}
for _a, _b in _SYN_PAIRS:
    _SYNONYMS.setdefault(_a, set()).add(_b)
    _SYNONYMS.setdefault(_b, set()).add(_a)
# German function words that add no retrieval signal.
_STOP = {
    "der", "die", "das", "und", "oder", "ist", "sind", "ein", "eine", "einen", "einem", "einer",
    "den", "dem", "des", "im", "in", "am", "an", "auf", "für", "mit", "von", "vom", "zu", "zum",
    "zur", "wie", "was", "wo", "wer", "ich", "du", "er", "es", "sie", "bei", "aus", "auch",
    "nicht", "sich", "dass", "als", "so", "nur", "noch", "schon", "wird", "werden", "kann",
    "muss", "soll", "hat", "haben", "über", "unter", "durch", "gegen", "ohne", "mehr",
}
_WORD_RE = re.compile(r"[a-zäöüß0-9°/.\-]+", re.IGNORECASE)
# Pure number / decimal / comma-decimal (e.g. "2301", "90.59", "12,5"). These flood a
# dimension figure's term set (unit conversions like "90.59 in") and, under the per-concept
# term cap, EVICT the meaningful words — so the real "Maße" figure loses to generic figures.
# Queries match on words, not raw values, so dropping number-terms costs no recall.
_NUMERIC = re.compile(r"^\d+(?:[.,]\d+)?$")

# A model code is an alpha-led alphanumeric token, optionally with a `/`·`.`·`-` separator
# (e.g. "fxstd/i", "flstf/1", "fxstdi"). OCR reads the "/I" variant tail as "/1" — fold 1->i on
# an alpha-heavy code so a query code meets a garbled caption code; bounded so plain words and
# real part numbers are left alone (returns None for them).
_CODE_RE = re.compile(r"^[a-z]{2,}[a-z0-9/.\-]*$")


def _normalize_code(tok: str) -> str | None:
    # Early-exit: skip tokens that cannot be model codes.
    # A token without '/' or digit passes through ONLY if it is short (≤7 chars): it returns the
    # token itself (not None) for the subsequent _CODE_RE + core checks. This covers the canonical
    # all-alpha form "fxstdi" (6 chars) while rejecting compound words like "sitzbank" (8) or
    # "seitenansicht" (14) that would never be model codes. The 7-char cap is chosen because real
    # Harley model codes top out at ~7 stripped chars (e.g. "flhtkse"); longer all-alpha tokens have
    # no slash/digit garble to bridge and match by equality/substring anyway.
    if not tok or ("/" not in tok and not any(c.isdigit() for c in tok) and len(tok) > 7):
        return None
    if not _CODE_RE.match(tok):
        return None
    core = tok.replace("/", "").replace(".", "").replace("-", "")
    if len(core) < 4 or not core[:2].isalpha():
        return None
    # Fold OCR '1'->'i' only on an alpha-dominant code (<=2 non-alpha chars), so "fxstd1"->"fxstdi"
    # but a genuine part number like "abc123" is left unfolded.
    if sum(c.isalpha() for c in core) >= len(core) - 2:
        core = core.replace("1", "i")
    return core


# Sized so a LONG section survives whole: the alphabetical body-term fill previously cut a
# 136-term concept (the OM Serviceplan) at 40 — everything past ~'g' was evicted, including
# öl/wechsel/motoröl, so "Ölwechsel-Intervall" match_count was 0 and the concept unreachable.
_MAX_TERMS_PER_CONCEPT = 160


def _decompound(tok: str) -> set[str]:
    """Extract compound stems from a token. If the token contains any stem, emit both the
    token and the extracted stem(s) — so 'motoröl' yields {'motoröl', 'motor', 'öl'}.
    Also emits deterministic aliases: spelled-out units ('kilometer' → 'km'), dimension
    adjectives ('lang' → 'länge'), and curated synonyms ('beifahrer' ↔ 'sozius')."""
    out = {tok}
    for s in _STEMS:
        if s != tok and s in tok:
            out.add(s)
    if tok in _UNIT_ALIASES:
        out.add(_UNIT_ALIASES[tok])
    if tok in _ADJ_DIM:
        out.add(_ADJ_DIM[tok])
    out |= _SYNONYMS.get(tok, set())
    return out


def tokenize(text: str | None) -> set[str]:
    """Lower-cased keyword tokens from `text`: drop stop-words + pure-numeric noise, keep unit
    tokens and compound stems (even if short), and any token of length >= _MIN_TOKEN_LEN.
    Compounds are decompounded to extract their constituent stems (e.g. 'motoröl' → 'motor', 'öl').
    Deterministic; no I/O."""
    out: set[str] = set()
    for raw in _WORD_RE.findall((text or "").lower()):
        t = raw.strip("/.-")
        if not t or t in _STOP:
            continue
        if t.isdigit() or _NUMERIC.match(t):
            continue
        if t in _UNIT_KEEP or t in _STEMS or len(t) >= _MIN_TOKEN_LEN:
            out |= _decompound(t)
    return out


# Curated bilingual (DE<->EN) tech-term bridge for GRIPS retrieval ONLY. A German question against
# an English transcript (or vice-versa) shares no surface tokens ("Vektordatenbank" vs "vector
# database"), so the authoritative section drops out of top-k. This expands the QUERY token set with
# cross-language equivalents (+ splits German compounds into their bridgeable parts) so the section
# is reachable. QUERY-ONLY — never doc tokens — so IDF/ranking are unchanged; opt-in via
# search(bridge=True) so it is fully inert for okf. Still deterministic: a fixed, transparent alias
# map, no embeddings (grep-not-RAG pillar). Grounded in measured eval misses
# (scripts/spike_grips_recall.py): typen->types, vektordatenbank->vector database.
_BRIDGE_PAIRS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("vektor", ("vector",)),
    ("datenbank", ("database", "db")),
    ("kante", ("edge",)),
    ("kanten", ("edges", "edge")),
    ("bedingt", ("conditional",)),
    ("bedingte", ("conditional",)),
    ("knoten", ("node", "nodes")),
    ("zustand", ("state",)),
    ("typ", ("type", "typed")),
    ("typen", ("types", "type", "typed")),
    ("thema", ("topic", "theme")),
    ("themen", ("topics", "themes", "topic", "theme")),
    ("werkzeug", ("tool",)),
    ("werkzeuge", ("tools", "tool")),
    ("auslöser", ("trigger",)),
    ("speicher", ("memory", "store")),
    ("einbettung", ("embedding",)),
    ("einbettungen", ("embeddings", "embedding")),
)


def _build_bridge() -> dict[str, set[str]]:
    """Symmetric DE<->EN alias map from `_BRIDGE_PAIRS` (each side expands to the other)."""
    m: dict[str, set[str]] = {}
    for de, ens in _BRIDGE_PAIRS:
        for en in ens:
            m.setdefault(de, set()).add(en)
            m.setdefault(en, set()).add(de)
    return m


_BRIDGE = _build_bridge()
# German compound constituents to extract by substring (len>=5, longest first) so
# "vektordatenbank" yields {vektor, datenbank} and each then bridges to its English equivalent.
_COMPOUND_PARTS: tuple[str, ...] = tuple(
    sorted((de for de, _ in _BRIDGE_PAIRS if len(de) >= 5), key=len, reverse=True))


def _bridge_query(qtoks: set[str]) -> set[str]:
    """Expand a QUERY token set with cross-language aliases + compound parts (hyphen/slash-joined
    like 'state-schema' and German solid compounds like 'vektordatenbank'), each then bridged to
    its equivalent. Additive and query-only — the returned set is a superset of `qtoks`. The atomic
    parts matter beyond translation: they replace the noisy substring matching a giant compound
    token would otherwise do against short doc terms (see search()'s bridge-mode matcher)."""
    extra: set[str] = set()
    for q in qtoks:
        extra |= _BRIDGE.get(q, set())
        for part in re.split(r"[-/]", q):
            if len(part) >= _MIN_TOKEN_LEN and part != q:
                extra.add(part)
                extra |= _BRIDGE.get(part, set())
        for part in _COMPOUND_PARTS:
            if part != q and part in q:
                extra.add(part)
                extra |= _BRIDGE.get(part, set())
    return qtoks | extra


_TYPE_BOOST = 2.0
_SPEC_WORDS = {
    "länge", "breite", "höhe", "tiefe", "gewicht", "maße", "abmessung", "abmessungen",
    "druck", "reifendruck", "radstand", "volumen", "leistung", "drehmoment", "kapazität",
    "mm", "cm", "kg", "bar", "nm", "kw", "ps", "liter",
}
_IMAGE_WORDS = {
    "bild", "foto", "abbildung", "zeig", "zeige", "grafik", "diagramm", "skizze", "ansicht",
    "aussehen", "aussieht", "darstellung",
}
# A schedule question ("Wann muss … gewechselt werden?", "Ölwechsel-Intervall?") answers from
# the maintenance-plan concept, but its wording (wann/fällig/intervall) shares no surface token
# with the plan's title — the how-to and spec sections genuinely overlap MORE lexically, so no
# additive boost reliably out-shouts idf (measured: +4 left the plan at rank 8, vocabulary
# injection inflated the competitors too). The intent must be DECISIVE, not additive: like the
# image-intent photo-first sort, a schedule question PARTITIONS plan-TITLED concepts first;
# within each partition ranking stays score-driven. Title-only, so prose mentions of
# "Intervalle" don't qualify.
_SCHEDULE_WORDS = {
    "wann", "intervall", "intervalle", "intervallen", "fällig", "häufig", "turnus",
    "wartungsintervall", "serviceintervall",
}
_SCHEDULE_TITLES = {"serviceplan", "wartungsplan", "inspektionsplan", "wartungsintervalle",
                    "serviceintervalle"}
# Dimension questions ("Wie lang/hoch/breit …") answer from the umbrella-titled dimension
# concept ("Maße" / "ABMESSUNGEN") — same decisive-partition mechanic.
_DIM_WORDS = {"länge", "breite", "höhe", "maße", "abmessung", "abmessungen"}
_DIM_TITLES = {"maße", "abmessungen", "modellabmessungen"}
_VIEW_WORDS = ("seitenansicht", "vorderansicht", "rückansicht", "draufsicht", "ansicht")
_PHOTO_BOOST = 3.0
_FIG_TABLE_BOOST = 0.5
# A query naming the SOURCE (channel/title, e.g. "Video von everlast ai") should beat a generic
# content match — comparable magnitude to _TYPE_BOOST, sized a bit higher so it wins ties against
# entries whose body also happens to mention the query words in passing. Only entries carrying
# `source_terms` (grips transcript concepts) are ever affected — okf entries have none, so this is
# inert for okf (regression-tested in test_source_boost_inert_without_source_terms).
_SOURCE_BOOST = 2.5

# A summary/overview-intent query ("Kernaussagen", "Zusammenfassung", …) should surface the
# distilled overview CONCEPT above its individual transcript SECTIONS. Grips-only: okf entries
# never carry type=="concept" (their type is product/section/figure/table), so this is inert for okf.
_SUMMARY_WORDS = {
    "kernaussagen", "kernaussage", "zusammenfassung", "zusammenfassen", "zusammengefasst",
    "überblick", "ueberblick", "hauptpunkte", "worum", "summary", "überblicksartig",
    # "Was sind die wichtigsten Themen des Kurses?" is an overview request — the distilled concept
    # is the answer, but it shares no lexical/translatable anchor with an English transcript ("Themen"
    # has no equivalent word in it), so only the summary boost can surface it.
    "themen", "thema", "hauptthemen", "themenübersicht",
}
_SUMMARY_BOOST = 3.0

# A match on a figure's INHERITED page text is a WEAKER signal than a match on its OWN title/body:
# a figure that merely sits near a measurement word in the page must not outrank the figure whose
# own content IS the measurement (the Multistrada "Maße" figure lost to unrelated figures whose
# mined page-text mentioned "länge/breite"). Inherited page-term matches count this fraction of an
# own-content match. Generic, domain-/language-free — replaces the hardcoded dimension-word boost.
_PAGE_TERM_WEIGHT = 0.4


def _figure_kind(title: str, body: str) -> str:
    """Classify a figure for image-intent ranking: 'photo' (a vehicle-view caption, e.g.
    '… Linke Seitenansicht' — needs the full-caption title), 'table' (a markdown grid body),
    else 'diagram'. So a „Foto"-request prefers the real photo over a spec table or a schematic."""
    t = (title or "").lower()
    if any(w in t for w in _VIEW_WORDS):
        return "photo"
    if "| ---" in (body or ""):
        return "table"
    return "diagram"


# A stichwort/TOC page is a WORD LIST with leader dots ("Sitzhöhe . . . . . 24") — it surface-
# matches almost any query term with high idf credit but contains no answerable content, so it
# hijacks anchor slots from the concept that actually answers (seen: OM "INDEX", Harley "G - A"
# after the term-cap raise). Detect by line shape: many lines carrying a spaced leader-dot run.
_LEADER_DOTS = re.compile(r"(?:\.\s?){3,}")
_INDEX_MIN_LINES = 8
_INDEX_MIN_RATIO = 0.4


def _is_index_like(body: str) -> bool:
    """True for an index/TOC-shaped body: >= _INDEX_MIN_LINES non-empty lines with a leader-dot
    run making up >= _INDEX_MIN_RATIO of all non-empty lines. Deterministic; no I/O."""
    lines = [ln for ln in (body or "").splitlines() if ln.strip()]
    hits = sum(1 for ln in lines if _LEADER_DOTS.search(ln))
    return hits >= _INDEX_MIN_LINES and hits / len(lines) >= _INDEX_MIN_RATIO


def _fold(s: str) -> str:
    """German umlaut/ß normalisation for inflection-tolerant matching: 'länge'→'lange',
    'größe'→'grosse'. So a query token meets a term that differs only by umlaut/inflection
    ('lange' vs 'länge'). Generic German handling, not a domain word list."""
    return s.replace("ä", "a").replace("ö", "o").replace("ü", "u").replace("ß", "ss")


def _match_score(query_tokens: set[str], term_set: set[str],
                 idf: dict[str, float] | None = None, *, bridge: bool = False) -> float:
    """Per query token, the weight of the term it hits — summed. Match = equality (umlaut-folded so
    'lange' meets 'länge'), a normalized model-code match, or a len>=4 substring either way. With
    `idf` the weight is the term's inverse-document-frequency (a hit on a RARE term like 'maße'
    counts more than a common one like 'motorrad'); when a token hits several terms the RAREST is
    taken. idf=None → every hit weighs 1.0 (the plain distinct-match count).

    `bridge` (grips-only) tightens the substring fallback to the `qf in ft` direction ONLY (query
    token is a substring of a longer doc term, the useful stem case). The reverse direction (a short
    doc term like 'bank'/'data'/'a' being a substring of a long bridged query compound like
    'vektordatenbank') is pure noise that steals high-idf credit and buries the authoritative
    section — the whole reason cross-language queries missed. Default False → okf matching unchanged."""
    fmap: dict[str, str] = {}          # folded term → an original term (for the idf lookup)
    for t in term_set:
        fmap.setdefault(_fold(t), t)
    term_codes = [(c, orig) for ft, orig in fmap.items() if (c := _normalize_code(ft))]

    def w(orig: str) -> float:
        return idf.get(orig, 1.0) if idf else 1.0

    total = 0.0
    for q in query_tokens:
        qf = _fold(q)
        if qf in fmap:
            total += w(fmap[qf])
            continue
        qc = _normalize_code(qf)
        code_hit = next((orig for c, orig in term_codes if qc and c == qc), None)
        if code_hit is not None:
            total += w(code_hit)
            continue
        if len(qf) >= 4:
            cands = [orig for ft, orig in fmap.items()
                     if qf in ft or (not bridge and ft in qf)]
            if cands:
                total += w(max(cands, key=w) if idf else cands[0])
    return total


def _match_count(query_tokens: set[str], term_set: set[str]) -> int:
    """Distinct query tokens that hit a term (umlaut-folded). The unweighted _match_score."""
    return int(round(_match_score(query_tokens, term_set, idf=None)))


_OWN_NOTE_MULT = 2.2       # title-hit: the query is squarely about this own note
_OWN_NOTE_MULT_BODY = 1.4  # body-only hit: a gentle nudge, not enough to hijack a transcript question


def search(entries: list[dict], query: str, *, top_k: int = 5,
           summary_boost: bool = False, bridge: bool = False,
           own_note_boost: bool = False) -> list[dict]:
    """Rank entries by distinct query-token matches + a type-boost. Spec words lift tables
    (_TYPE_BOOST). Image/photo words apply a differentiated figure boost: photos (_PHOTO_BOOST,
    highest) > diagrams (_TYPE_BOOST) > tables (_FIG_TABLE_BOOST, lowest), so a „Foto"-request
    prefers a vehicle-view photo over a schematic or spec table. Drops score-0 entries;
    deterministic tie-break by path.

    `summary_boost` is OPT-IN and gates the summary-intent concept boost below: only the grips
    Ask path (app/grips/retrieval.py:build_answer_messages) passes summary_boost=True. The
    sorter (ranks extend-target concepts on raw note text) and the writer (ranks concepts to
    cite on the writer topic — a topic like "Zusammenfassung zu X" would otherwise wrongly
    boost every concept) call search() without it, so the boost stays off for them. okf callers
    never pass it either, and it would be inert for them anyway (no type=="concept" entries)."""
    qtoks = tokenize(query)
    if bridge:
        qtoks = _bridge_query(qtoks)
    spec = bool(qtoks & _SPEC_WORDS)
    image = bool(qtoks & _IMAGE_WORDS)
    summary = bool(qtoks & _SUMMARY_WORDS)
    schedule = bool(qtoks & _SCHEDULE_WORDS)
    dim = bool(qtoks & _DIM_WORDS)
    # IDF over the workspace: a hit on a RARE term (e.g. 'maße' — only the dimension figure has it)
    # outweighs a hit on a COMMON one ('motorrad' — everywhere), so the authoritative concept beats
    # the Allerweltstreffer. Standard term-frequency weighting; no embeddings (grep-not-RAG).
    df: dict[str, int] = {}
    for e in entries:
        for t in set(e.get("terms") or []) | set(e.get("page_terms") or []):
            df[t] = df.get(t, 0) + 1
    n_docs = max(1, len(entries))
    idf = {t: math.log(1 + n_docs / c) for t, c in df.items()}
    scored: list[dict] = []
    for e in entries:
        own = _match_score(qtoks, set(e.get("terms") or []), idf, bridge=bridge)
        page = _match_score(qtoks, set(e.get("page_terms") or []), idf, bridge=bridge)
        base = own + _PAGE_TERM_WEIGHT * page      # own content full weight; inherited page-text weak
        # A summary-intent query should surface the overview concept even when its distilled
        # wording has thin raw overlap with the query — fold the boost into `base` itself (ahead
        # of the zero-gate) rather than only post-gate, so it can lift a concept over the
        # `base == 0` cutoff. Still additive + guarded by type=="concept": inert for okf (no
        # type=="concept" entries there) and inert without a summary word. ALSO gated on the
        # opt-in `summary_boost` flag so it applies ONLY on the Ask path, not sorter/writer.
        if summary_boost and summary and e.get("type") == "concept":
            base += _SUMMARY_BOOST
            # NB additive (base += ) so a topical concept still outranks an irrelevant one; a fully
            # ambiguous summary query (zero overlap with any concept) ties all concepts at the boost
            # floor → arbitrary tie-break (deterministic by path). Acceptable: such a query is
            # inherently ambiguous.
        if base == 0:
            continue
        score = float(base)
        if spec and e.get("type") == "table":
            score += _TYPE_BOOST
        if image and e.get("type") == "figure":
            kind = e.get("figure_kind", "diagram")    # old bundles default to diagram
            score += (_PHOTO_BOOST if kind == "photo"
                      else _FIG_TABLE_BOOST if kind == "table"
                      else _TYPE_BOOST)
        st = set(e.get("source_terms") or [])
        if st and (qtoks & st):
            score += _SOURCE_BOOST
        # Own authored notes (grips) are the Second Brain's primary content but are short, so they
        # lose to long transcripts that substring-match a shared word ("work"→"workflow"). Boost an
        # own note ONLY when the query hits its TITLE (genuinely on-topic) — not an incidental body
        # word — so it can't hijack a transcript question that merely shares a term. Grips-only;
        # okf entries have no own_note key so this is inert there.
        if own_note_boost and e.get("own_note"):
            score *= _OWN_NOTE_MULT if (qtoks & set(e.get("title_terms") or [])) else _OWN_NOTE_MULT_BODY
        scored.append({**e, "score": score})
    # Decisive intent partitions (see _SCHEDULE_WORDS/_DIM_WORDS above): plan-/umbrella-TITLED
    # concepts first for schedule/dimension questions, score order within each partition. At
    # most a handful of concepts per doc carry such a title, so the score ranking still fills
    # the remaining top-k slots.
    def _first(e) -> int:
        title = tokenize(e.get("title") or "")
        if schedule and ((title & _SCHEDULE_TITLES) or e.get("table_kind") == "schedule"):
            return 0
        if dim and (title & _DIM_TITLES):
            return 0
        return 1
    if schedule or dim:
        scored.sort(key=lambda e: (_first(e), -e["score"], e["path"]))
    else:
        scored.sort(key=lambda e: (-e["score"], e["path"]))
    return scored[:top_k]


def build(concepts: list["Concept"], page_texts: list[str] | None = None) -> list[dict]:
    """Per-concept index entries (deterministic). Figures also mine their page's text
    (page_texts[extra['page']]) so a figure inherits the callout/legend wording printed near it.
    `product` concepts are skipped — the overview text is broad and would match most queries;
    identity is reached via the body concepts and the grep fallback. Index/TOC-shaped concepts
    (see _is_index_like) are skipped for the inverse reason: they match everything and answer
    nothing; their content stays reachable on disk (grep fallback)."""
    entries: list[dict] = []
    for c in concepts:
        if c.type == "product":
            continue
        if _is_index_like(c.body or ""):
            continue                     # stichwort/TOC pages: word lists, no answerable content
        title_terms = tokenize(c.title or "")
        own_rest = tokenize(f"{c.description or ''} {c.body or ''}")
        page = (c.extra or {}).get("page")
        # A figure INHERITS its page's surrounding text (a callout/legend printed near it). That is
        # a WEAKER signal than the figure's OWN title/body — a generic figure that merely sits near a
        # measurement word in the page text must not outrank the figure whose own content IS the
        # measurement. So keep inherited page terms in a SEPARATE field, weighted down at search.
        page_terms: set[str] = set()
        if c.type == "figure" and isinstance(page, int) and page_texts and 0 <= page < len(page_texts):
            page_terms = tokenize(page_texts[page])
        own_rest -= title_terms
        page_terms -= (title_terms | own_rest)        # page-ONLY terms (not already in own content)
        # Title/caption terms FIRST so the cap can't evict them (the 'softail'/'seitenansicht'
        # eviction bug); own body terms (sorted for determinism) fill the remaining budget.
        terms = (sorted(title_terms) + sorted(own_rest))[:_MAX_TERMS_PER_CONCEPT]
        entry = {
            "path": c.path,
            "type": c.type,
            "title": (c.title or "").strip(),
            "page": page if isinstance(page, int) else None,
            "terms": terms,
        }
        page_only = sorted(page_terms)[:_MAX_TERMS_PER_CONCEPT]
        if page_only:
            entry["page_terms"] = page_only
        if c.type == "figure":
            entry["figure_kind"] = _figure_kind(c.title or "", c.body or "")
        if c.type == "table" and (c.extra or {}).get("table_kind"):
            entry["table_kind"] = c.extra["table_kind"]   # e.g. "schedule" (marker matrix)
        entries.append(entry)
    return entries
