# agent/app/okf/links.py
"""Deterministic cross-link generation for OKF bundles (no LLM, no network).

A bundle is a graph: per OKF §5, concepts link to each other with ordinary markdown links and the
relationship KIND is conveyed by surrounding prose. This pass mines the references a document ALREADY
contains — figure callouts („Siehe Abbildung 8") and un-numbered-figure↔section title matches — and
records them on each Concept.links as Link(kind, title, target) edges. The pass is a pure function of
the already-built concepts; render happens in okf.dump_frontmatter."""
from __future__ import annotations

import re

from offline_rag.okf.okf import Concept, Link

# „Abbildung N" / „Abb. N" / „Fig. N" / „Tabelle N" — N is 1–3 digits (not a model number).
_FIG_NUM = re.compile(r"\b(?:Abb(?:ildung|\.)?|Fig(?:ur|\.)?)\s*(\d{1,3})", re.IGNORECASE)
_TBL_NUM = re.compile(r"\bTabelle\s*(\d{1,3})", re.IGNORECASE)
_SOFT_HYPHEN = "­"
_LINESPLIT = re.compile(r"(\w)-\s*\n\s*(\w)")   # "Abbil-\ndung" → "Abbildung"


def _normalize_ocr(text: str) -> str:
    """Repair the two OCR artifacts that break callout matching: soft-hyphens inside words and a
    hyphen+newline line-split. Conservative — only joins a hyphen directly between word chars."""
    t = (text or "").replace(_SOFT_HYPHEN, "")
    return _LINESPLIT.sub(r"\1\2", t)


def _number_from_title(title: str) -> int | None:
    m = _FIG_NUM.search(title or "") or _TBL_NUM.search(title or "")
    return int(m.group(1)) if m else None


def _figure_number_map(concepts: list[Concept]) -> dict[int, str]:
    """{figure/table number → path} mined from titles. First occurrence wins on a collision."""
    out: dict[int, str] = {}
    for c in concepts:
        if c.type in ("figure", "table"):
            n = _number_from_title(c.title or "")
            if n is not None:
                out.setdefault(n, c.path)
    return out


def _cited_numbers(body: str) -> set[int]:
    """Distinct figure/table numbers a concept body references (OCR-tolerant)."""
    t = _normalize_ocr(body)
    return {int(n) for n in _FIG_NUM.findall(t)} | {int(n) for n in _TBL_NUM.findall(t)}


# Relationship kind labels (German; OKF §5 — the kind lives in the prose around the link).
_K_PARENT = "Übergeordnet"      # section/figure → product
_K_CONTAINS = "Enthält"         # product → section
_K_FIGURE = "Abbildung"         # section → figure
_K_MENTIONED = "Erwähnt in"     # figure → citing section
_K_COVERS = "Behandelt in"      # figure → same-titled section (title-match)

_NON_ALNUM = re.compile(r"[^a-zäöüß0-9 ]+")


def _norm_title(s: str) -> str:
    return _NON_ALNUM.sub("", (s or "").lower()).strip()


def _kind_for_existing(src: Concept, target_path: str) -> str:
    """Label a pre-existing build link (the product↔section hub) by direction."""
    if src.type == "product":
        return _K_CONTAINS          # product → its sections
    if target_path.lstrip("/").startswith("product/"):
        return _K_PARENT            # section/figure → the product overview
    return ""


def add_cross_links(concepts: list[Concept]) -> None:
    """Populate each Concept.links with de-duped rich Link edges (OKF §5). Mutates in place.
    (1) upgrade existing bare-string hub links to Links carrying the target's title;
    (2) add bidirectional section↔figure callout edges (mined „Abbildung N");
    (3) add bidirectional figure↔section edges by title-match for un-numbered figures."""
    by_path = {c.path: c for c in concepts}
    title_of = {p: (c.title or p) for p, c in by_path.items()}
    fignum = _figure_number_map(concepts)

    # Accumulate edges per source path as ordered, de-duped (kind,title,target) tuples.
    acc: dict[str, list[Link]] = {c.path: [] for c in concepts}
    seen: dict[str, set[str]] = {c.path: set() for c in concepts}

    def add(src_path: str, kind: str, target: str) -> None:
        tgt = "/" + target.lstrip("/")
        rel = tgt.lstrip("/")
        if rel not in by_path or rel == src_path or tgt in seen[src_path]:
            return
        seen[src_path].add(tgt)
        acc[src_path].append(Link(kind, title_of[rel], tgt))

    for c in concepts:
        # (1) existing hub links (bare strings the build set)
        for raw in c.links:
            ln = Link.of(raw)
            add(c.path, ln.kind or _kind_for_existing(c, ln.target), ln.target)
        # (2) figure callouts mined from this concept's body
        if c.type in ("section", "record", "release"):
            for n in sorted(_cited_numbers(c.body)):
                fig = fignum.get(n)
                if fig:
                    add(c.path, _K_FIGURE, fig)              # section → figure
                    add(fig, _K_MENTIONED, c.path)           # figure → section (back-link)

    # (3) title-match for un-numbered figures
    sec_by_title: dict[str, str] = {}
    for c in concepts:
        if c.type in ("section", "record", "release"):
            key = _norm_title(c.title or "")
            if key:
                sec_by_title.setdefault(key, c.path)
    for c in concepts:
        if c.type in ("figure", "table") and _number_from_title(c.title or "") is None:
            sec = sec_by_title.get(_norm_title(c.title or ""))
            if sec:
                add(c.path, _K_COVERS, sec)                  # figure → section
                add(sec, _K_FIGURE, c.path)                  # section → figure

    for c in concepts:
        c.links = acc[c.path]
