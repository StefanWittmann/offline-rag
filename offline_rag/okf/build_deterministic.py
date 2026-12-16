"""Deterministic OKF build, modelled on state-chat's `structured` method: scan for
version-bearing heading lines, split the doc into one entry per version, dedup by
(series, version), and emit one `type: release` concept per entry plus a `type: product`
overview. No LLM in the structure step — deterministic and length-independent, so the
uniserv benchmark reproduces exactly (40 = 22 Release + 18 Version)."""
from __future__ import annotations

import re
from datetime import datetime, timezone

from offline_rag.okf.okf import Concept

_LEAD = r"[#>*\-\s]*"            # tolerate markdown heading markers + whitespace
GENERIC_FALLBACK = [r"^#+\s"]


def _pattern_from_example(line: str) -> str | None:
    m = re.match(rf"{_LEAD}([A-Za-z][\w ]*?)\s+v?\d+(?:\.\d+)+", line)
    if not m:
        return None
    return rf"^{_LEAD}{re.escape(m.group(1).strip())}\s+v?\d+(?:\.\d+)+"


def infer_entry_patterns(markdown: str) -> list[str]:
    patterns: list[str] = []
    for line in markdown.splitlines():
        p = _pattern_from_example(line)
        if p and p not in patterns:
            patterns.append(p)
    return patterns or GENERIC_FALLBACK


def split_entries(markdown: str, patterns: list[str]) -> list[str]:
    compiled = [re.compile(p) for p in patterns]
    lines = markdown.splitlines()
    starts = [i for i, ln in enumerate(lines) if any(c.match(ln) for c in compiled)]
    return ["\n".join(lines[i:(starts[k + 1] if k + 1 < len(starts) else len(lines))])
            for k, i in enumerate(starts)]


def entry_attributes(entry: str) -> dict:
    head = entry.splitlines()[0] if entry.strip() else ""
    sm = re.match(rf"{_LEAD}([A-Za-z][\w ]*?)\s*v?\d", head)
    vm = re.search(r"v?\d+(?:\.\d+)+", head) or re.search(r"\d+", head)
    dm = re.search(r"\d{4}-\d{2}-\d{2}", entry)
    return {"series": sm.group(1).strip() if sm else None,
            "version": vm.group() if vm else None,
            "date": dm.group() if dm else None}


def _preprocess(markdown: str) -> str:
    """Split lines where PyMuPDF joined a bold metadata block and a release heading on
    one line: '**Version 2.1.9.100** Release 3.2.0.0 ' → two lines.
    This restores the 6 Release headings that PyMuPDF merges with preceding Version
    metadata. No-op on MarkItDown reference markdown (no bold-joined lines there)."""
    def _split_combined(line: str) -> str:
        m = re.match(r'(\*\*[^*]+\*\*)\s+((?:Release|Version)\s+v?\d+(?:\.\d+)+.*)', line)
        if m:
            return m.group(1) + '\n' + m.group(2)
        return line
    return '\n'.join(_split_combined(ln) for ln in markdown.splitlines())


def _dedup(entries: list[str]) -> list[tuple[str, dict]]:
    """One entry per (series, version, date), keeping the longest (richest) body.
    The date discriminator is needed because uniserv.md has two genuine sub-releases
    both labeled 'Version 2.1.3' with different dates (2017-12-20 and 2017-11-16).
    Same-version entries with different dates are kept separately; same-version +
    same-date entries (e.g. a PyMuPDF repeated heading for the same release) are
    collapsed, keeping the longest body."""
    best: dict[tuple, tuple[str, dict]] = {}
    for e in entries:
        a = entry_attributes(e)
        if a["version"] is None:
            continue
        key = (a["series"], a["version"], a["date"])
        if key not in best or len(e) > len(best[key][0]):
            best[key] = (e, a)
    return list(best.values())


def _slug(series: str | None, version: str, date: str | None = None) -> str:
    base = f"{(series or 'rel').lower()}-{version}".replace(".", "-")
    if date:
        base += f"-{date.replace('-', '')}"  # append date as YYYYMMDD
    return re.sub(r"[^a-z0-9\-]+", "-", base).strip("-")


def build(markdown: str, *, product: str = "uniserv") -> list[Concept]:
    markdown = _preprocess(markdown)
    entries = _dedup(split_entries(markdown, infer_entry_patterns(markdown)))
    build_ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    releases: list[Concept] = []
    for body, a in entries:
        version = a["version"]
        ts = f"{a['date']}T00:00:00Z" if a["date"] else build_ts
        releases.append(Concept(
            type="release",
            path=f"releases/{_slug(a['series'], version, a['date'])}.md",
            title=f"{product.capitalize()} {a['series']} {version}",
            description=f"{a['series']} {version}",
            resource=f"urn:{product}:release:{version}",
            tags=["release", product, (a["series"] or "").lower()],
            timestamp=ts,
            body=body,
            extra={"series": a["series"], "version": version},
            links=[f"/product/{product}.md"]))
    overview = Concept(
        type="product",
        path=f"product/{product}.md",
        title=product.capitalize(),
        description=f"{product.capitalize()} product — {len(releases)} releases.",
        resource=f"urn:{product}:product",
        tags=[product, "product"],
        timestamp=build_ts,
        body=f"# {product.capitalize()}\n\nKnowledge bundle of {len(releases)} releases.",
        links=[f"/{r.path}" for r in releases])
    return [overview, *releases]
