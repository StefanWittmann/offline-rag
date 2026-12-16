"""OKF (Open Knowledge Format) bundle primitives — read/write a directory of markdown
concept files with YAML frontmatter, per Google's OKF v0.1. No network.

A bundle is a directory tree; one markdown file per concept. `type` is the only required
frontmatter field. `index.md` (directory listing) and `log.md` (update history) are
reserved. Cross-links are absolute (begin with `/`, relative to the bundle root) and each
asserts a relationship between concepts."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

import yaml

RESERVED = {"index.md", "log.md"}
_STD_KEYS = {"type", "title", "description", "resource", "tags", "timestamp"}


class Link(NamedTuple):
    """An OKF §5 relationship edge, rendered as a markdown link in the body `## Related` block.
    `kind` is a short German relationship label (prose conveys the kind per §5, not the link),
    `title` is the target concept's title (link text), `target` is the absolute bundle-root path."""
    kind: str
    title: str
    target: str

    @staticmethod
    def of(x) -> "Link":
        return x if isinstance(x, Link) else Link("", "", str(x))


def wikilink(doc: str | None, path: str, text: str = "") -> str:
    """Obsidian-Verweis auf ein Konzept: [[doc/pfad-ohne-md|Text]]. Ohne `doc` die alte
    OKF-Form [Text](/pfad.md)."""
    rel = path.lstrip("/")
    if not doc:
        return f"[{text or rel}](/{rel})"
    ziel = f"{doc}/{rel[:-3] if rel.endswith('.md') else rel}"
    text = re.sub(r"[\[\]|]", " ", text or "").strip()
    return f"[[{ziel}|{text}]]" if text else f"[[{ziel}]]"


_MD_TARGET = re.compile(r"\]\((/[^)]+)\)")
_WIKI_TARGET = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]")


def link_targets(text: str) -> list[str]:
    """Bündel-absolute Ziele (`/pfad.md`) aus beiden Verweisformen, in Reihenfolge:
    Markdown `[T](/pfad.md)` (OKF) und Obsidian `[[doc/pfad|T]]` (erste Pfadstufe = Dokument)."""
    found: list[tuple[int, str]] = [(m.start(), m.group(1)) for m in _MD_TARGET.finditer(text)]
    for m in _WIKI_TARGET.finditer(text):
        teile = m.group(1).strip().split("/", 1)
        if len(teile) == 2:
            ziel = teile[1] if teile[1].endswith((".md", ".png", ".jpg")) else teile[1] + ".md"
            found.append((m.start(), "/" + ziel))
    return [z for _, z in sorted(found)]


@dataclass
class Concept:
    type: str                       # OKF: the ONLY required field
    path: str                       # bundle-relative, e.g. "releases/release-3-11-0-0.md"
    title: str | None = None
    description: str | None = None
    resource: str | None = None
    tags: list[str] = field(default_factory=list)
    timestamp: str | None = None    # ISO 8601
    body: str = ""
    links: list = field(default_factory=list)        # OKF §5 edges: str path or Link
    extra: dict = field(default_factory=dict)         # any additional frontmatter keys


def dump_frontmatter(c: Concept, doc: str | None = None) -> str:
    fm: dict = {"type": c.type}
    if c.title:
        fm["title"] = c.title
    if c.description:
        fm["description"] = c.description
    if c.resource:
        fm["resource"] = c.resource
    if c.tags:
        fm["tags"] = c.tags
    if c.timestamp:
        fm["timestamp"] = c.timestamp
    # NB: c.extra is deliberately NOT written — frontmatter stays the OKF reserved set (generic).
    # extra (page/region/index/tier) lives only in memory for build-time consumers.
    head = yaml.safe_dump(fm, sort_keys=False, allow_unicode=True).strip()
    parts = [f"---\n{head}\n---", c.body.rstrip()]
    if c.links:  # OKF §5 relationships, rendered as absolute markdown links in the body
        rows = []
        for raw in c.links:
            ln = Link.of(raw)
            label = f"{ln.kind}: " if ln.kind else ""
            text = ln.title or ln.target
            rows.append(f"- {label}{wikilink(doc, ln.target, text)}")
        parts.append("## Related\n" + "\n".join(rows))
    return "\n\n".join(p for p in parts if p).rstrip() + "\n"


def parse_frontmatter(text: str) -> tuple[dict, str]:
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    _, fm_text, body = parts
    return (yaml.safe_load(fm_text) or {}), body.lstrip("\n")


def write_bundle(concepts: list[Concept], bundle_dir: str | Path, *,
                 title: str, description: str, method: str) -> Path:
    root = Path(bundle_dir)
    root.mkdir(parents=True, exist_ok=True)
    by_dir: dict[str, list[Concept]] = {}
    for c in concepts:
        if not c.type:
            raise ValueError(f"concept {c.path} has no type (OKF requires it)")
        p = root / c.path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(dump_frontmatter(c, root.name), encoding="utf-8")
        by_dir.setdefault(str(Path(c.path).parent), []).append(c)
    # per-subdirectory index.md (reserved)
    for d, cs in by_dir.items():
        if d == ".":
            continue
        lines = [f"# {d}", ""]
        lines += [f"- {wikilink(root.name, c.path, c.title or c.path)}"
                  for c in sorted(cs, key=lambda x: x.path)]
        (root / d / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # root index.md (reserved)
    rlines = [f"# {title}", "", description, ""]
    for d in sorted(by_dir):
        if d == ".":
            rlines += [f"- {wikilink(root.name, c.path, c.title or c.path)}"
                       for c in sorted(by_dir["."], key=lambda x: x.path)]
        else:
            rlines.append(f"- {wikilink(root.name, d + '/index.md', d + '/')}")
    (root / "index.md").write_text("\n".join(rlines) + "\n", encoding="utf-8")
    # log.md (reserved, OKF §7)
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (root / "log.md").write_text(
        f"# Log\n\n- {ts} · build · method={method} · concepts={len(concepts)}\n",
        encoding="utf-8")
    return root


def load_bundle(bundle_dir: str | Path) -> list[Concept]:
    root = Path(bundle_dir)
    out: list[Concept] = []
    for p in sorted(root.rglob("*.md")):
        if p.name in RESERVED:
            continue
        fm, body = parse_frontmatter(p.read_text(encoding="utf-8"))
        # split a trailing "## Related" section back into links (inverse of dump_frontmatter)
        links: list[str] = []
        rel = re.search(r"\n*##\s+Related\s*\n", body)
        if rel:
            links = link_targets(body[rel.end():])
            body = body[: rel.start()].rstrip()
        out.append(Concept(
            type=fm.get("type", ""), path=str(p.relative_to(root)),
            title=fm.get("title"), description=fm.get("description"),
            resource=fm.get("resource"), tags=fm.get("tags") or [],
            timestamp=fm.get("timestamp"), body=body, links=links,
            extra={k: v for k, v in fm.items() if k not in _STD_KEYS}))
    return out


def resolve_links(bundle_dir: str | Path) -> list[str]:
    """Absolute cross-links (`](/...)`) whose target file is missing. OKF consumers MUST
    tolerate broken links, but the producer's own bundle should have none."""
    root = Path(bundle_dir)
    broken: list[str] = []
    for p in root.rglob("*.md"):
        for target in link_targets(p.read_text(encoding="utf-8")):
            if not (root / target.lstrip("/")).exists():
                broken.append(target)
    return broken
