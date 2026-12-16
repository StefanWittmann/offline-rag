"""Reading-orientation auto-correct for photographed notes (app/okf/orient.py).

A phone photo of a turned flashcard is sideways even after EXIF transpose, which degrades VLM
transcription. We detect the upright rotation by transcribing all four rotations (Qwen) and letting
the chat model pick the most coherent German, ONCE per document, then rotate every page. Offline (the model
calls are monkeypatched)."""
import pytest
from PIL import Image

from offline_rag.okf import orient


@pytest.fixture(autouse=True)
def _enable_orient(monkeypatch):
    """This module tests the orientation path itself, so re-enable it (conftest disables it
    globally for the rest of the suite). Individual tests may set it back to 0."""
    monkeypatch.setenv("OKF_AUTO_ORIENT", "1")


def _img(w, h):
    return Image.new("RGB", (w, h), (180, 180, 180))


# --- _judge_best: parse the chat model's A/B/C/D choice -------------------------------------------------

@pytest.mark.parametrize("reply,expected", [
    ("B", 1), ("a", 0), ("Variante C", 2), ("D.", 3),
    ("", -1), ("keine", -1), ("3", -1),     # only A-D count; a digit is not a valid label
])
def test_judge_best_parses_choice(monkeypatch, reply, expected):
    monkeypatch.setattr("offline_rag.okf.model.omlx_message",
                        lambda msg, *, max_tokens=None, model_name=None: reply)
    assert orient._judge_best(["w", "x", "y", "z"]) == expected


# --- detect_rotation: candidate index → CCW degrees --------------------------------------------

def test_detect_rotation_maps_judge_index_to_degrees(monkeypatch):
    monkeypatch.setattr(orient, "_transcribe_rotation", lambda base, deg, me: f"text-{deg}")
    monkeypatch.setattr(orient, "_judge_best", lambda texts: 1)     # candidate index 1 → 90°
    assert orient.detect_rotation(_img(40, 60)) == 90


def test_detect_rotation_zero_when_judge_unclear(monkeypatch):
    monkeypatch.setattr(orient, "_transcribe_rotation", lambda base, deg, me: "x")
    monkeypatch.setattr(orient, "_judge_best", lambda texts: -1)
    assert orient.detect_rotation(_img(40, 60)) == 0


# --- orient_pages: detect once, apply to all ---------------------------------------------------

def test_orient_pages_rotates_all_to_detected(monkeypatch):
    monkeypatch.setattr(orient, "detect_rotation", lambda img: 90)
    out = orient.orient_pages([_img(40, 60), _img(20, 80)])
    assert [p.size for p in out] == [(60, 40), (80, 20)]   # each rotated 90° CCW (dims swapped)


def test_orient_pages_noop_on_zero(monkeypatch):
    monkeypatch.setattr(orient, "detect_rotation", lambda img: 0)
    pages = [_img(40, 60)]
    assert orient.orient_pages(pages) is pages


def test_orient_pages_disabled_by_env(monkeypatch):
    monkeypatch.setenv("OKF_AUTO_ORIENT", "0")
    monkeypatch.setattr(orient, "detect_rotation", lambda img: 90)   # would rotate if reached
    pages = [_img(40, 60)]
    assert orient.orient_pages(pages) is pages


def test_orient_pages_best_effort_on_error(monkeypatch):
    def _boom(_img):
        raise RuntimeError("vision down")
    monkeypatch.setattr(orient, "detect_rotation", _boom)
    pages = [_img(40, 60)]
    assert orient.orient_pages(pages) is pages       # never raises; returns the originals


def test_orient_pages_empty_is_noop():
    assert orient.orient_pages([]) == []


def test_orient_pages_votes_by_majority(monkeypatch):
    # Three sampled pages (first/middle/last); the modal rotation wins even if one page disagrees.
    seq = iter([90, 270, 90])     # pages[0]=90, pages[mid]=270, pages[last]=90 → mode 90
    monkeypatch.setattr(orient, "detect_rotation", lambda img: next(seq))
    out = orient.orient_pages([_img(40, 60), _img(40, 60), _img(40, 60)])
    assert all(p.size == (60, 40) for p in out)      # all rotated 90°, not 270°
