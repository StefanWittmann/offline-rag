"""Graph-native okf answer retrieval: anchor (index) → follow ## Related edges (1-hop) → pack.

Replaces the multi-round ReAct gather with deterministic graph navigation: the retrieval index finds
an entry concept, then the bundle's OKF §5 cross-links pull in the connected neighbourhood (referenced
figures, parent section, related concepts) in ONE deterministic hop — no model calls. Output is shaped
exactly like the old find_relevant_concepts gather (Human… → AI tool_call → ToolMessage → placeholder),
so synthesize + concepts_touched + the figure-image guard work unchanged. A keyword grep
fallback (also deterministic, one pass) covers the synonym/compound questions the index anchor misses.
Pure except for reading concept .md files under the bundle root."""
from __future__ import annotations

import re as _re
import uuid as _uuid
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage

from offline_rag.okf import retrieval_index as ri
from offline_rag.okf.okf import link_targets

_RELATED_HDR = _re.compile(r"\n##\s+Related\s*\n")
_RESERVED = {"index.md", "log.md"}

_TOP_K = 5
_MAX_NEIGHBORS = 6           # 1-hop edges pulled in beyond the anchors
_ANCHOR_FULL_N = 3           # first N packed concepts get a full body, the rest a snippet
_FULL_CAP = 2400
_SNIPPET_CAP = 800

# Whole-document fallback for generic prompts. The retrieval index is keyword-based (grep-not-RAG),
# so a non-keyword prompt — "gib mir eine Zusammenfassung", "Spickzettel", "Kernaussagen", "stelle
# mir Multiple-Choice-Fragen", "erkläre jede Karteikarte" — anchors NOTHING and dead-ends on
# "Keine passenden Konzepte gefunden". For a SMALL workspace (photo notes, short docs) the right move
# is to pack EVERY concept: a summary should see the whole document, not a lucky keyword match. Gated
# on size — a large manual keeps keyword anchoring (hundreds of concepts can't be packed wholesale).
_OVERVIEW_MAX_CONCEPTS = 24
_OVERVIEW_TYPE_ORDER = {"product": 0, "section": 1, "figure": 2, "table": 3, "record": 4}
_OVERVIEW_RE = _re.compile(
    r"zusammenfass|fasse?\b.*\bzusammen|überblick|uberblick|kernaussage|kernpunkt|hauptpunkt|"
    r"das wichtigste|wichtigsten punkte|spickzettel|steckbrief|merkzettel|\bbericht\b|"
    r"worum geht|um was geht|wovon handelt|was steht.*drin|was enthält|"
    r"erkläre?\b.*\b(alles|dokument|jede|alle|karteikarte)|"
    r"multiple.?choice|\bquiz\b|teste mich|karteikarte|lernkarte|übungsfrage|"
    r"\bsummary\b|overview|cheat ?sheet|key ?points|key ?takeaways|tl;?dr|summari[sz]e|"
    r"what'?s this about",
    _re.IGNORECASE)


def is_overview_intent(question: str) -> bool:
    """True for whole-document prompts (summary / cheat-sheet / key-points / quiz / flashcards) that
    have no specific keyword to anchor on."""
    return bool(_OVERVIEW_RE.search(question or ""))


def _overview_paths(root: Path, entries: list[dict]) -> list[str]:
    """EVERY concept .md under the bundle (ordered product→section→figure→table) for a whole-document
    answer — enumerated from disk, not the retrieval index, so identity/product concepts the index
    omits are still included. [] for a large doc (keep keyword anchoring) or an empty workspace."""
    files = [str(p.relative_to(root)) for p in sorted(root.rglob("*.md"))
             if p.name not in _RESERVED and not p.is_symlink()]
    if not files or len(files) > _OVERVIEW_MAX_CONCEPTS:
        return []
    type_of = {e["path"]: e.get("type", "") for e in entries}
    return sorted(files, key=lambda p: (_OVERVIEW_TYPE_ORDER.get(type_of.get(p, ""), 9), p))


def _read(root: Path, rel: str) -> str:
    p = root / rel
    try:
        return p.read_text(encoding="utf-8") if p.is_file() else ""
    except OSError:
        return ""


def _related_targets(body: str) -> list[str]:
    """Bundle-relative paths from a concept body's `## Related` block (absolute `/…md` → strip the
    leading slash). Ordered, de-duped, reserved files excluded."""
    m = _RELATED_HDR.search(body)
    if not m:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for ziel in link_targets(body[m.end():]):
        t = ziel.lstrip("/")
        if t not in seen and Path(t).name not in _RESERVED:
            seen.add(t)
            out.append(t)
    return out


def _pack(root: Path, convo: list, question: str, paths: list[str],
          meta: dict[str, dict]) -> list:
    """Shape `paths` (anchors first) into the find_relevant_concepts gather message triple."""
    if not paths:
        text = "Keine passenden Konzepte gefunden."
    else:
        lines = [f"{len(paths)} relevante Konzepte:"]
        for i, rel in enumerate(paths):
            e = meta.get(rel, {})
            lines.append(f"{rel} ({e.get('type', '?')}) — {e.get('title', '')}")
            cap = _FULL_CAP if i < _ANCHOR_FULL_N else _SNIPPET_CAP
            for sl in _read(root, rel)[:cap].splitlines():
                if sl.strip():
                    lines.append(f"  {sl}")
        text = "\n".join(lines)
    # The concept LIST (titles) goes into the tool-call ARGS; the full bodies stay in the
    # ToolMessage content (the synthesis input).
    concept_list = [{"path": rel, "type": meta.get(rel, {}).get("type", ""),
                     "title": meta.get(rel, {}).get("title", "")} for rel in paths]
    tid = "frc-" + _uuid.uuid4().hex[:8]
    return list(convo) + [
        AIMessage(content="", tool_calls=[
            {"name": "find_relevant_concepts", "id": tid,
             "args": {"query": question, "concepts": concept_list}}]),
        ToolMessage(name="find_relevant_concepts", tool_call_id=tid, content=text),
        AIMessage(content=""),    # placeholder discarded final — dropped by [len(convo):-1]
    ]


_MAX_TABLE_INSERTS = 3


def _prefer_same_page_tables(anchors: list[str], entries: list[dict],
                             meta: dict[str, dict]) -> list[str]:
    """Insert the same-page TABLE concept ahead of a figure anchor. A figure anchor is often the
    VLM read of a page whose table concept carries the same facts DETERMINISTICALLY (raw grid +
    unpivoted per-model lines) — when both exist, the synthesis must see the table version first
    (the figure's ambiguous grid caused the FXSTDI seat-height misread). Bounded, dedup'd, and
    skipped for image-intent questions by the caller (there the figure IS the answer)."""
    tables_by_page: dict[tuple[str, int], list[str]] = {}
    for e in entries:
        if e.get("type") == "table" and isinstance(e.get("page"), int):
            slug = e["path"].split("/", 1)[0]
            tables_by_page.setdefault((slug, e["page"]), []).append(e["path"])
    if not tables_by_page:
        return anchors
    out: list[str] = []
    inserted = 0
    for ap in anchors:
        e = meta.get(ap, {})
        if e.get("type") == "figure" and isinstance(e.get("page"), int):
            slug = ap.split("/", 1)[0]
            for tp in tables_by_page.get((slug, e["page"]), []):
                if tp not in out and tp not in anchors and inserted < _MAX_TABLE_INSERTS:
                    out.append(tp)
                    inserted += 1
        if ap not in out:
            out.append(ap)
    return out


_MAX_PAGE_TEXT_INSERTS = 2


def _add_page_text(anchors: list[str], entries: list[dict], meta: dict[str, dict]) -> list[str]:
    """Put the text section that is running on a figure anchor's page right after the figure.
    A figure note holds what the vision model read IN the drawing; the words printed AROUND it —
    footnotes, legends, captions ("* Länge: 2301 mm (ohne Topcase)") — live in the section whose
    text runs over that page. That section is the last one starting on or before the page
    (document order breaks ties). Without it the model sees "2301*" but not what the star
    means. Bounded and dedup'd; skipped for image-intent questions by the caller."""
    starts: dict[str, list[tuple[int, str]]] = {}
    for e in entries:
        if e.get("type") == "section" and isinstance(e.get("page"), int):
            starts.setdefault(e["path"].split("/", 1)[0], []).append((e["page"], e["path"]))
    if not starts:
        return anchors
    out: list[str] = []
    inserted = 0
    for ap in anchors:
        if ap not in out:
            out.append(ap)
        e = meta.get(ap, {})
        if e.get("type") != "figure" or not isinstance(e.get("page"), int):
            continue
        before = [s for s in starts.get(ap.split("/", 1)[0], []) if s[0] <= e["page"]]
        if not before:
            continue
        sp = max(before)[1]
        if sp not in out and inserted < _MAX_PAGE_TEXT_INSERTS:
            out.append(sp)
            inserted += 1
    return out


def build_graph_answer_messages(root, question: str, convo: list, *,
                                image_intent: bool = False, entries=None) -> list:
    """Anchor via the index → expand 1-hop along `## Related` edges → pack. For an image-intent
    question, photo figures are preferred among the anchors (a clean figure_kind filter — the
    irreducible photo signal, not a tuning boost).

    `entries` may be a pre-loaded list from `ri.load_workspace_index`; when None (default) the
    index is loaded from disk (back-compat for all existing callers)."""
    root = Path(root)
    if entries is None:
        entries = ri.load_workspace_index(root)
    meta = {e["path"]: e for e in entries}
    hits = ri.search(entries, question, top_k=_TOP_K)
    if image_intent:
        hits = sorted(hits, key=lambda h: (0 if h.get("figure_kind") == "photo" else 1))
    anchors = [h["path"] for h in hits]
    if not image_intent:
        anchors = _prefer_same_page_tables(anchors, entries, meta)
        anchors = _add_page_text(anchors, entries, meta)
    # Generic/overview prompts, and any query that anchors NOTHING, get the WHOLE small workspace as
    # context instead of dead-ending on "Keine passenden Konzepte gefunden" (see _OVERVIEW_* above).
    if is_overview_intent(question) or not anchors:
        whole = _overview_paths(root, entries)
        if whole:
            return _pack(root, convo, question, whole, meta)
    seen = set(anchors)
    neighbors: list[str] = []
    for ap in anchors:
        # ## Related targets are DOC-relative (`/figures/x.md`); the workspace addresses concepts
        # slug-prefixed (`<slug>/figures/x.md`), so resolve each edge against the anchor's slug.
        slug = ap.split("/", 1)[0]
        for tgt in _related_targets(_read(root, ap)):
            full = tgt if tgt.startswith(slug + "/") else f"{slug}/{tgt}"
            if full not in seen and len(neighbors) < _MAX_NEIGHBORS:
                seen.add(full)
                neighbors.append(full)
    return _pack(root, convo, question, anchors + neighbors, meta)


def build_grep_answer_messages(root, question: str, convo: list, *, entries=None) -> list:
    """Deterministic fallback: rank every concept by how many DISTINCT query tokens (decompounded)
    appear in its file, pack the top matches. One pass, no ReAct — covers synonym/compound questions
    (Motoröl→öl→Ölsorte) the index anchor missed.

    `entries` may be a pre-loaded list from `ri.load_workspace_index`; when None (default) the
    index is loaded from disk (back-compat for all existing callers)."""
    root = Path(root)
    if entries is None:
        entries = ri.load_workspace_index(root)
    meta = {e["path"]: e for e in entries}
    toks = {t for t in ri.tokenize(question) if len(t) >= 3}
    scored: list[tuple[int, str]] = []
    for p in sorted(root.rglob("*.md")):
        if p.name in _RESERVED or p.is_symlink():
            continue
        text = _read(root, str(p.relative_to(root))).lower()
        n = sum(1 for t in toks if t in text)
        if n:
            scored.append((n, str(p.relative_to(root))))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return _pack(root, convo, question, [rel for _, rel in scored[:_TOP_K]], meta)
