"""Bundle-jailed filesystem tools for the agentic chat: glob / grep / read over ONE
bundle directory. Paths are resolved against and confined to the bundle root (the root is
bound by closure, not a tool argument), so the model cannot escape the bundle."""
from __future__ import annotations

import re
from pathlib import Path

from langchain_core.tools import tool

from offline_rag.okf import retrieval_index as ri

_FIND_TOP_K = 5
_SNIPPET_CHARS = 600

# Bound what the tools feed back into the agent's context. grep returns one line PER MATCH
# (with content, so the agent can answer without reading whole files), but a common term can
# match hundreds of lines in a large bundle — cap the lines shown so it can't flood the
# context (the COUNT in the header is always exact, uncapped). read truncates one huge file.
_GREP_MAX_LINES = 60
_READ_MAX_CHARS = 8000


def _safe(root: Path, rel: str) -> Path | None:
    try:
        p = (root / rel).resolve()
    except Exception:
        return None
    return p if (p == root or root in p.parents) else None


def _stable_stem(path: str) -> str:
    """The leading 'type-index' part of a concept filename stem — 'section-001-0-0' -> 'section-001',
    'page-0001-00' -> 'page-0001'. Used to recover a near-miss concept path (the gather agent
    sometimes mangles the slug suffix). No digit group → the whole stem."""
    stem = Path(path).stem
    m = re.match(r"^(.*?[-_]\d+)", stem)
    return m.group(1) if m else stem


def make_fs_tools(bundle_dir: str | Path) -> list:
    root = Path(bundle_dir).resolve()

    @tool
    def glob_concepts(pattern: str) -> str:
        """List bundle files matching a glob (e.g. 'releases/*.md', '**/*.md')."""
        try:
            hits = sorted(str(p.relative_to(root)) for p in root.glob(pattern) if not p.is_symlink())
        except ValueError as e:
            return f"error: {e}"
        return "\n".join(hits) or "(no matches)"

    @tool
    def grep_concepts(regex: str) -> str:
        """Search all bundle markdown for a regex. The FIRST line is the exact match COUNT
        ('N matches'); each following line is ONE matching line WITH its content,
        'relpath:lineno: <text>'. You can usually ANSWER DIRECTLY from these lines — only
        read_concept when you need the surrounding context. To COUNT concepts of a kind, grep
        '^type: <kind>' and report the number from the FIRST line (never tally lines yourself).
        Prefer a SPECIFIC multi-word pattern to cut noise; if you see '(+N more)', narrow it."""
        try:
            rx = re.compile(regex)
        except re.error as e:
            return f"error: invalid regex: {e}"
        total = 0
        shown: list[str] = []
        for p in sorted(root.rglob("*.md")):
            if p.is_symlink():
                continue
            rel = p.relative_to(root)
            for i, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                if rx.search(ln):
                    total += 1
                    if len(shown) < _GREP_MAX_LINES:
                        shown.append(f"{rel}:{i}: {ln.strip()[:200]}")
        if not total:
            return "0 matches"
        if total > len(shown):
            shown.append(f"… (+{total - len(shown)} more; refine the regex to narrow)")
        return f"{total} matches\n" + "\n".join(shown)

    def _read_text(p: Path) -> str:
        text = p.read_text(encoding="utf-8")
        if len(text) > _READ_MAX_CHARS:
            return text[:_READ_MAX_CHARS] + f"\n\n… (truncated, +{len(text) - _READ_MAX_CHARS} chars; grep a specific term)"
        return text

    def _prefix_matches(prefix: str) -> list[Path]:
        """Bundle .md files whose stem is, or starts with, the stable 'type-index' prefix."""
        if not prefix:
            return []
        return sorted(
            p for p in root.rglob("*.md")
            if p.is_file() and not p.is_symlink()
            and (p.stem == prefix or p.stem.startswith(prefix + "-"))
        )

    @tool
    def read_concept(path: str) -> str:
        """Read one bundle file by its bundle-relative path. A NEAR-MISS path (e.g. a slightly
        wrong slug) is auto-resolved to the matching concept when unambiguous; otherwise the
        candidate paths are listed. A large file is truncated — grep a specific term to jump to
        the part you need."""
        p = _safe(root, path)
        if p is not None and p.is_file():
            return _read_text(p)
        if p is None:
            # Outside the bundle / unresolvable — never help escape the jail.
            return f"error: '{path}' is outside the bundle or not a file"
        # In-bundle path that isn't a file — commonly a mangled slug. Recover by stable prefix.
        cands = _prefix_matches(_stable_stem(path))
        if len(cands) == 1:
            return _read_text(cands[0])
        if cands:
            rel = ", ".join(str(c.relative_to(root)) for c in cands[:5])
            return f"error: '{path}' not found; did you mean: {rel}"
        return f"error: '{path}' is outside the bundle or not a file"

    def _load_index(root: Path) -> list[dict]:
        return ri.load_workspace_index(root)

    def _snippet(rel: str) -> str:
        p = _safe(root, rel)
        if p is None or not p.is_file():
            return ""
        text = p.read_text(encoding="utf-8")
        return text[:_SNIPPET_CHARS] + (" …" if len(text) > _SNIPPET_CHARS else "")

    @tool
    def find_relevant_concepts(query: str) -> str:
        """Find the concepts most relevant to a question and return their CONTENT directly.
        Use this FIRST for any question about a specific value, spec, dimension, or figure —
        it ranks tables/figures/sections by keyword overlap (with the document's own wording)
        and returns each match's body, so you can answer WITHOUT a separate read_concept. Each
        result starts with its bundle path '<doc>/<kind>/<file>.md (<type>) — <title>' followed
        by the body snippet."""
        hits = ri.search(_load_index(root), query, top_k=_FIND_TOP_K)
        if not hits:
            return "Keine passenden Konzepte im Index. Nutze grep_concepts / read_concept."
        lines = [f"{len(hits)} relevante Konzepte:"]
        for h in hits:
            lines.append(f"{h['path']} ({h.get('type', '?')}) — {h.get('title', '')}")
            snip = _snippet(h["path"])
            for sl in snip.splitlines():
                if sl.strip():
                    lines.append(f"  {sl}")
        return "\n".join(lines)

    return [glob_concepts, grep_concepts, read_concept, find_relevant_concepts]
