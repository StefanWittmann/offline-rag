# agent/app/okf/pages.py
"""Map a concept's position in the joined page-text back to its source PDF page.

`build_hybrid.build` runs over `"\n\n".join(page_texts)` — a single string — so a section
concept loses which PDF page it came from. These helpers recover it deterministically (no LLM):
the page boundaries are known from `page_texts` + the join separator, so a concept's char offset
in the joined string maps to a page index."""
from __future__ import annotations


def page_offsets(page_texts: list[str], sep: str = "\n\n") -> list[int]:
    """Start char-offset of each page within `sep.join(page_texts)`.
    Page 0 starts at 0; page i starts after pages 0..i-1 and i separators."""
    offsets: list[int] = []
    pos = 0
    for i, text in enumerate(page_texts):
        if i:
            pos += len(sep)
        offsets.append(pos)
        pos += len(text)
    return offsets


def page_for_offset(offsets: list[int], pos: int) -> int:
    """The page index whose span contains char offset `pos` (the largest i with
    `offsets[i] <= pos`). Empty offsets → 0; `pos` before the first start → 0."""
    page = 0
    for i, start in enumerate(offsets):
        if start <= pos:
            page = i
        else:
            break
    return page


def tag_concept_pages(concepts: list, page_texts: list[str], joined: str,
                      sep: str = "\n\n") -> None:
    """Tag each non-`product` concept with `extra["page"]` = the 0-based PDF page index its
    content starts on, located by its first non-blank body line in `joined` (with a 60-char
    body-prefix fallback). Best-effort: a concept whose body cannot be located is left untagged.
    Figures/tables are not in the text-concept list (they carry their own page), so only the
    product overview is explicitly skipped. Mutates `concepts` in place."""
    offsets = page_offsets(page_texts, sep)
    for c in concepts:
        if getattr(c, "type", "") == "product":
            continue
        body = c.body or ""
        head = next((ln.strip() for ln in body.splitlines() if ln.strip()), "")
        pos = joined.find(head) if head else -1
        if pos < 0 and body.strip():
            pos = joined.find(body.strip()[:60])
        if pos < 0:
            continue
        c.extra["page"] = page_for_offset(offsets, pos)
