# agent/app/okf/identity.py
"""Document IDENTITY helpers, kept when the manual segmenter is deleted. The cover/title page
(product/model/year) and the TOC region are needed so prose docs stay identity-greppable
("Welches Motorrad?") even without a numbered-section split. Pure, no LLM. Self-contained so it
lifts into the private pdf2okf builder."""
from __future__ import annotations

import re

# A numbered heading/TOC line: N, N.N or N.N.N then text. Small numbers only (1–2 digits).
_NUM = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,2}){0,2})\s+(\S.*)$")
_DOTLEADER = re.compile(r"\.{3,}")                 # a TOC dot-leader run
_MIN_TOC_LINES = 4          # a real TOC block has at least this many dot-leader lines in a run
_MAX_GAP = 3                # tolerate wrapped-title / blank gaps between TOC lines


def _is_toc_line(line: str) -> bool:
    """A TOC entry line: a numbered line carrying a dot-leader. Dot-leaders are the reliable
    TOC signal — the body has NONE (numbered body headings never carry a dot-leader). Trailing
    page numbers alone are deliberately NOT used here: body lines can end in a number, which
    would balloon the detected region into the body (a bug found in the spike)."""
    return bool(_NUM.match(line)) and bool(_DOTLEADER.search(line))


def detect_toc_region(markdown: str) -> tuple[int, int] | None:
    """The inclusive (start_line, end_line) span of the TOC over markdown.splitlines(), or None.
    Because dot-leader lines occur only in the TOC, first→last dot-leader line IS the TOC span;
    a monotonic run-length check validates it is a real clustered TOC, not stray numbered lines."""
    lines = markdown.splitlines()
    toc_idx = [i for i, l in enumerate(lines) if _is_toc_line(l)]
    if len(toc_idx) < _MIN_TOC_LINES:
        return None
    largest = cur = 1
    for a, b in zip(toc_idx, toc_idx[1:]):
        cur = cur + 1 if (b - a) <= _MAX_GAP else 1
        largest = max(largest, cur)
    if largest < _MIN_TOC_LINES:
        return None
    return (toc_idx[0], toc_idx[-1])


_TITLE_PAGE_MAX = 4000      # cap the folded-in title page so a stray preamble can't bloat it


def title_page_text(markdown: str, first_section_line: int) -> str:
    """The document's title/cover page: the text BEFORE the table of contents (or, when no TOC
    is detectable, before the first located section). This region carries the document IDENTITY
    — product/model name, document type, year, part number — which the section split would
    otherwise discard along with the TOC. Stopping at the TOC keeps the dot-leader noise OUT."""
    lines = markdown.splitlines()
    span = detect_toc_region(markdown)
    end = span[0] if span is not None else max(first_section_line, 0)
    return "\n".join(lines[:end]).strip()[:_TITLE_PAGE_MAX]


def overview_title(title_page: str, product: str) -> str:
    """A human overview title from the first one or two short title-page lines (a manual cover's
    document type + product name, e.g. 'BEDIENUNGSANLEITUNG 2024 — 701 Supermoto'); falls back
    to the product slug when there is no usable title page."""
    meaningful = [l.strip() for l in title_page.splitlines()
                  if l.strip() and not l.strip().isdigit()]
    if not meaningful:
        return product.capitalize()
    title = meaningful[0]
    if len(meaningful) > 1 and len(title) <= 40 and len(meaningful[1]) <= 40:
        title = f"{title} — {meaningful[1]}"
    return title[:80]
