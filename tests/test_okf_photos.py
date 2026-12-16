import io

import pdfplumber
import pytest
from PIL import Image

from offline_rag.okf import photos


def _png(w, h, color=(200, 120, 60)):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


def test_assemble_pdf_one_page_per_image_in_order():
    pdf = photos.assemble_pdf([_png(40, 60), _png(60, 40)])
    assert pdf[:5] == b"%PDF-"
    with pdfplumber.open(io.BytesIO(pdf)) as doc:
        assert len(doc.pages) == 2
        assert round(doc.pages[0].width) == 40   # first image (40 wide) stays first
        assert round(doc.pages[1].width) == 60   # second image (60 wide) stays second


def test_assemble_pdf_downscales_huge_photo():
    # A 4000px-long-edge photo must be downscaled so the page long edge <= _MAX_EDGE (in points).
    pdf = photos.assemble_pdf([_png(4000, 3000)])
    with pdfplumber.open(io.BytesIO(pdf)) as doc:
        page = doc.pages[0]
        assert max(page.width, page.height) <= photos._MAX_EDGE + 1


def test_assemble_pdf_applies_exif_orientation():
    # Orientation=6 means "rotate 90° CW on display"; exif_transpose must swap the dimensions.
    img = Image.new("RGB", (20, 10), (10, 20, 30))
    exif = img.getexif()
    exif[0x0112] = 6  # Orientation
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    out = photos._normalise(buf.getvalue())
    assert out.size == (10, 20)  # transposed


def test_assemble_pdf_empty_raises():
    with pytest.raises(ValueError):
        photos.assemble_pdf([])


def test_assemble_pdf_all_undecodable_raises():
    with pytest.raises(ValueError):
        photos.assemble_pdf([b"not-an-image", b"also-bad"])


def test_assemble_pdf_skips_undecodable_but_keeps_rest():
    pdf = photos.assemble_pdf([b"not-an-image", _png(30, 30)])
    with pdfplumber.open(io.BytesIO(pdf)) as doc:
        assert len(doc.pages) == 1


def test_assemble_pdf_applies_auto_orientation(monkeypatch):
    # A sideways phone photo must be turned upright before it becomes a PDF page. assemble_pdf
    # delegates to orient.orient_pages; here we fake it as a 90° CCW turn and assert the page rotated.
    monkeypatch.setattr(photos.orient, "orient_pages",
                        lambda pages: [p.rotate(90, expand=True) for p in pages])
    pdf = photos.assemble_pdf([_png(40, 60)])           # 40×60 → 90° → 60×40
    with pdfplumber.open(io.BytesIO(pdf)) as doc:
        assert round(doc.pages[0].width) == 60
        assert round(doc.pages[0].height) == 40


def test_assemble_pdf_auto_orient_off_skips_probe(monkeypatch):
    # auto_orient=False must NOT call orient.orient_pages (no VLM probe on an explicit opt-out).
    def _boom(_pages):
        raise AssertionError("orient.orient_pages must not be called when auto_orient=False")
    monkeypatch.setattr(photos.orient, "orient_pages", _boom)
    pdf = photos.assemble_pdf([_png(40, 60)], auto_orient=False)
    with pdfplumber.open(io.BytesIO(pdf)) as doc:
        assert round(doc.pages[0].width) == 40          # unrotated
