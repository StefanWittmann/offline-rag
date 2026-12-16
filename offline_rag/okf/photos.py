"""Assemble photographed pages into a single PDF for the okf build pipeline.

Phone photos carry EXIF orientation and are large; we normalise (transpose + RGB + downscale)
and write one image per page, in the given order. The resulting PDF is a full-page-raster,
no-text-layer document — exactly what the image-only ingest regime (extract.is_image_only_pdf)
routes to the VLM transcription path."""
from __future__ import annotations

import io
import logging

from PIL import Image, ImageOps

from offline_rag.okf import orient

try:  # iPhone photos are HEIC; register the decoder if available (best-effort).
    from pillow_heif import register_heif_opener
    register_heif_opener()
except Exception:  # noqa: BLE001 — no HEIC support → HEIC bytes simply fail to decode and are skipped
    pass

log = logging.getLogger("offline_rag.okf")

# Long-edge cap (px → PDF points at 72dpi). Bounds PDF size and the VLM render while keeping
# page text legible. The VLM pass additionally caps pixels (vision._fit_pixel_budget).
_MAX_EDGE = 2000


def _normalise(data: bytes) -> Image.Image:
    """Decode one image, honour EXIF rotation, convert to RGB, and downscale to <= _MAX_EDGE."""
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img)          # honour phone rotation
    img = img.convert("RGB")
    w, h = img.size
    scale = _MAX_EDGE / max(w, h)
    if scale < 1:
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    return img


def assemble_pdf(images: list[bytes], *, auto_orient: bool = True) -> bytes:
    """Return a single PDF, one normalised image per page, in the given order. Raises ValueError
    on an empty list or when no image is decodable. Blocking — call inside asyncio.to_thread.

    `auto_orient` (default on) corrects the pages' *reading* orientation via orient.orient_pages —
    a phone photo of a turned note is sideways even after EXIF transpose, and a sideways page
    degrades VLM transcription. Detection runs ONCE for the batch (the stack shares one
    orientation); best-effort, never fails the assembly."""
    if not images:
        raise ValueError("no images to assemble")
    pages: list[Image.Image] = []
    for data in images:
        try:
            pages.append(_normalise(data))
        except Exception:  # noqa: BLE001 — skip an undecodable image, keep the rest
            log.warning("okf photos: skipping an undecodable image", exc_info=True)
    if not pages:
        raise ValueError("no decodable images")
    if auto_orient:
        pages = orient.orient_pages(pages)
    buf = io.BytesIO()
    pages[0].save(buf, format="PDF", save_all=True, append_images=pages[1:])
    return buf.getvalue()
