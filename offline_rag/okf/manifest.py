"""The .okfz manifest: bundle type + per-doc identity/version metadata.

`type` is authoritative for import routing (never the filename). `okf_version`
gates compatibility — only a matching MAJOR imports."""
from __future__ import annotations

import json

OKF_VERSION = "1"
_VALID_TYPES = {"document", "workspace"}


class BundleError(Exception):
    """A portable-bundle problem the user should see (bad type/version/archive)."""


def doc_entry(slug: str, source_sha256: str, built_at: str, method: str,
              concept_count: int, figure_count: int) -> dict:
    return {
        "slug": slug, "source_sha256": source_sha256, "built_at": built_at,
        "method": method, "concept_count": concept_count, "figure_count": figure_count,
    }


def build_manifest(bundle_type: str, docs: list[dict]) -> dict:
    if bundle_type not in _VALID_TYPES:
        raise BundleError(f"invalid bundle type: {bundle_type!r}")
    return {"okf_version": OKF_VERSION, "type": bundle_type, "docs": list(docs)}


def dump_manifest(m: dict) -> bytes:
    return json.dumps(m, ensure_ascii=False, sort_keys=True).encode("utf-8")


def parse_manifest(data: bytes) -> dict:
    try:
        return json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        raise BundleError(f"unreadable manifest: {e}") from e


def validate_manifest(m: dict) -> None:
    if not isinstance(m, dict):
        raise BundleError("manifest is not an object")
    if m.get("type") not in _VALID_TYPES:
        raise BundleError(f"invalid bundle type: {m.get('type')!r}")
    ver = str(m.get("okf_version", ""))
    if ver.split(".")[0] != OKF_VERSION.split(".")[0]:
        raise BundleError(f"unsupported bundle version {ver!r} (need {OKF_VERSION})")
