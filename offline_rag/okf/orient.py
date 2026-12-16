"""Detect and correct the *reading* orientation of photographed pages.

Phone photos of handwritten notes are routinely rotated 90°/180° relative to the text: the
PAPER was turned, not the phone, so EXIF transpose (which only undoes the phone's own rotation)
leaves the writing sideways. A sideways page degrades VLM transcription — empirically Qwen-4B
reads an upright flashcard near-perfectly but drops/garbles words on the 90°-rotated original.

Detection is hard for this stack: Tesseract OSD is printed-text-only (no-ops on handwriting) and
the VLM gets absolute clockwise/counter-clockwise reasoning backwards. What IS reliable is a
TWO-MODEL vote on the *result*: transcribe the page at all four rotations with the vision model
(Qwen), then let the chat model pick the most coherent German — a pure text judgment
it's good at. We detect ONCE per document (the mode over a few sampled pages, since a photo stack
shares one orientation) and apply it to every page — bounding cost to ~one detection per upload.

Best-effort throughout: any failure leaves images unchanged, so ingest never fails on orientation.
Disable with OKF_AUTO_ORIENT=0.
"""
from __future__ import annotations

import base64
import io
import logging
import os
import re
from collections import Counter

from PIL import Image

log = logging.getLogger("offline_rag.okf")

_CANDIDATES = (0, 90, 180, 270)   # CCW rotations tried; index ↔ A/B/C/D below

_TRANSCRIBE_PROMPT = (
    "Transkribiere den handschriftlichen Text auf dieser Seite exakt auf Deutsch, Zeile für "
    "Zeile. Gib nur den Text aus. /no_think")

_JUDGE_HEAD = (
    "Unten stehen vier OCR-Transkriptionen DERSELBEN handschriftlichen Seite, jede aus einer "
    "anderen Bilddrehung. Nur EINE stammt vom richtig ausgerichteten Bild; die übrigen sind aus "
    "gedrehten Bildern und enthalten mehr Lesefehler und Wortsalat. Wähle die sprachlich "
    "kohärenteste, fehlerärmste deutsche Variante. Antworte mit GENAU EINEM Buchstaben — A, B, C "
    "oder D — und sonst nichts. /no_think")

_LABELS = "ABCD"


def _downscale_uri(im: Image.Image, max_edge: int) -> str:
    w, h = im.size
    scale = max_edge / max(w, h)
    if scale < 1:
        im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _transcribe_rotation(base: Image.Image, deg: int, max_edge: int) -> str:
    from langchain_core.messages import HumanMessage  # local: keep module import light
    from offline_rag.okf.model import omlx_message
    im = base.rotate(deg, expand=True) if deg else base
    msg = HumanMessage(content=[{"type": "text", "text": _TRANSCRIBE_PROMPT},
                                {"type": "image_url", "image_url": {"url": _downscale_uri(im, max_edge)}}])
    return omlx_message(msg, max_tokens=320)            # Qwen (OKF_VISION_MODEL default)


def _judge_best(texts: list[str]) -> int:
    """The chat model picks the most coherent of the four transcriptions → its index (0..3); -1 if unclear."""
    from langchain_core.messages import HumanMessage
    from offline_rag.okf.model import omlx_message
    block = "\n\n".join(f"=== Variante {_LABELS[i]} ===\n{t.strip()}" for i, t in enumerate(texts))
    out = omlx_message(HumanMessage(content=f"{_JUDGE_HEAD}\n\n{block}"),
                       max_tokens=4, model_name="")     # "" → shared chat model (MODELL)
    # An ISOLATED A-D letter — word-boundaried so "Variante C" picks C, not the 'A' inside the word.
    m = re.search(r"\b([ABCD])\b", (out or "").upper())
    return _LABELS.index(m.group(1)) if m else -1


def detect_rotation(img: Image.Image, max_edge: int = 1500) -> int:
    """The CCW rotation (one of _CANDIDATES) that makes `img` read upright: transcribe at all four
    rotations (Qwen) and let the chat model pick the most coherent German. Returns 0 on any failure."""
    base = img.convert("RGB")
    texts = [_transcribe_rotation(base, deg, max_edge) for deg in _CANDIDATES]
    idx = _judge_best(texts)
    return _CANDIDATES[idx] if 0 <= idx < len(_CANDIDATES) else 0


def orient_pages(pages: list[Image.Image]) -> list[Image.Image]:
    """Rotate every page upright (best-effort). A photo stack shares one orientation, so we DETECT
    once — the mode over up to 3 sampled pages (first/middle/last) for robustness — and apply it to
    all. No-op when OKF_AUTO_ORIENT=0, on an empty list, on a 0° result, or on any error."""
    if os.getenv("OKF_AUTO_ORIENT", "1") == "0" or not pages:
        return pages
    try:
        n = len(pages)
        sample_idx = sorted({0, n // 2, n - 1})
        votes = [detect_rotation(pages[i]) for i in sample_idx]
        deg = Counter(votes).most_common(1)[0][0]
    except Exception:  # noqa: BLE001 — orientation is best-effort; never fail ingest on it
        log.warning("okf orient: detection failed; leaving pages as-is", exc_info=True)
        return pages
    if not deg:
        return pages
    log.info("okf orient: rotating %d page(s) %d° CCW to upright (votes=%s)", len(pages), deg, votes)
    return [p.rotate(deg, expand=True) for p in pages]
