import json
from offline_rag.okf import workspace as ws


def _doc(root, slug, sha):
    d = root / slug
    (d / "figures").mkdir(parents=True)
    (d / ".okf-doc.json").write_text(json.dumps(ws.manifest.doc_entry(
        slug, sha, "t", "hybrid", 1, 0)), encoding="utf-8")


def test_version_decision_add_skip_replace(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    assert ws.version_decision(root, "doc", "h1") == "add"      # not present
    _doc(root, "doc", "h1")
    assert ws.version_decision(root, "doc", "h1") == "skip"     # same slug+hash
    assert ws.version_decision(root, "doc", "h2") == "replace"  # same slug, new hash


def test_remove_doc(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    _doc(root, "doc", "h1")
    assert (root / "doc").exists()
    ws.remove_doc(root, "doc")
    assert not (root / "doc").exists()
