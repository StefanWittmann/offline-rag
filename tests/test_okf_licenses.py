"""Import-scope license gate: the okf subtree (what lifts into the permissive
pdf2okf builder) must be AGPL-free. pymupdf/pymupdf4llm/fitz are AGPL (Artifex);
they may remain elsewhere in the agent (State-Chat) but NOT under app/okf/."""
import ast
from pathlib import Path

OKF_DIR = Path(__file__).resolve().parents[1] / "app" / "okf"
BANNED = {"fitz", "pymupdf", "pymupdf4llm"}


def _imported_modules(py: Path) -> set[str]:
    tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    return mods


def test_okf_subtree_imports_no_agpl():
    offenders = {}
    for py in OKF_DIR.rglob("*.py"):
        banned = _imported_modules(py) & BANNED
        if banned:
            offenders[str(py.relative_to(OKF_DIR.parent.parent))] = sorted(banned)
    assert not offenders, f"AGPL imports found under app/okf/: {offenders}"
