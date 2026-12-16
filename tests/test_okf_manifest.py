import pytest
from offline_rag.okf import manifest as mf


def test_build_and_roundtrip():
    d = mf.doc_entry("uniserv", "abc123", "2026-06-20T00:00:00Z", "hybrid+vision", 40, 0)
    m = mf.build_manifest("workspace", [d])
    assert m["okf_version"] == mf.OKF_VERSION
    assert m["type"] == "workspace"
    assert m["docs"][0]["slug"] == "uniserv"
    assert mf.parse_manifest(mf.dump_manifest(m)) == m


def test_validate_rejects_bad_type():
    with pytest.raises(mf.BundleError):
        mf.validate_manifest({"okf_version": "1", "type": "nope", "docs": []})


def test_validate_rejects_incompatible_major():
    with pytest.raises(mf.BundleError):
        mf.validate_manifest({"okf_version": "2", "type": "workspace", "docs": []})


def test_validate_accepts_good():
    mf.validate_manifest({"okf_version": "1", "type": "document", "docs": []})  # no raise
