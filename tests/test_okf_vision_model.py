"""The okf vision path (describe_page / transcribe_table) can run on a SEPARATE model from
chat+synthesis: Qwen3.5-4B-vision reads the spec tables far better than the shared chat model
(bench: agent/scripts/bench_vision_models.py — 100% vs 82%, and faster). Setting OKF_VISION_MODEL
routes only the vision calls to it; schema-inference + structured synthesis stay on OMLX_MODEL.
Offline (constructs clients, no oMLX call)."""
import io as _io
import time
import types

import pytest
from PIL import Image as _Image

from offline_rag import config
from offline_rag.model import make_model
import offline_rag.okf.model as okfm
import offline_rag.okf.vision as vision


@pytest.fixture(autouse=True)
def _clear_vision_model_cache():
    """Clear the vision model cache after each test to prevent cross-test pollution."""
    yield
    okfm._vision_models.clear()


def test_make_model_honours_model_override():
    assert make_model(model="some-vision-model").model_name == "some-vision-model"


def test_make_model_defaults_to_omlx_model():
    assert make_model().model_name == config.OMLX_MODEL


def test_vision_model_falls_back_to_chat_model_when_unset(monkeypatch):
    monkeypatch.setattr(config, "OKF_VISION_MODEL", "")
    assert okfm._make_vision_model() is okfm._model


def test_vision_model_uses_okf_vision_model_when_set(monkeypatch):
    monkeypatch.setattr(config, "OKF_VISION_MODEL", "Qwen3.5-4B-MLX-6.8bit-vision")
    vm = okfm._make_vision_model()
    assert vm is not okfm._model
    assert vm.model_name == "Qwen3.5-4B-MLX-6.8bit-vision"
    # same oMLX endpoint — only the model id differs
    assert vm.openai_api_base == okfm._model.openai_api_base


def test_make_model_accepts_a_request_timeout():
    assert make_model(timeout=90).request_timeout == 90
    assert make_model().request_timeout is None   # default unchanged (no timeout)


def test_vision_model_has_a_per_call_timeout(monkeypatch):
    # A hung oMLX vision call must NOT block the figure loop forever — on prod it froze the OM
    # build at "Abbildungen lesen 20/84" with the seconds ticking past the 180s budget (the
    # loop-top budget check is unreachable while stuck inside describe_page). The dedicated VLM
    # carries a per-call request timeout so a hang raises → the loop's except skips it → continues.
    monkeypatch.setattr(config, "OKF_VISION_MODEL", "Qwen3.5-4B-MLX-6.8bit-vision")
    vm = okfm._make_vision_model()
    assert isinstance(vm.request_timeout, (int, float)) and vm.request_timeout > 0


# --- figure-pass time budget (so a heavily-illustrated manual never hangs the build) --------

def _mock_figure_loop(monkeypatch, n_regions: int):
    """Mock the figure loop's deps so figure_concepts runs offline with n distinct regions."""
    monkeypatch.setattr(vision.extract, "figure_regions",
                        lambda *a, **k: [types.SimpleNamespace(page_index=i, bbox=(i, 0, i + 1, 1),
                                                               caption="") for i in range(n_regions)])
    monkeypatch.setattr(vision, "render_page_png", lambda p, i: b"png")
    monkeypatch.setattr(vision.extract, "crop_page_png", lambda png, bbox: bytes([bbox[0] % 256]))
    seq = iter(range(10 ** 9))
    monkeypatch.setattr(vision.extract, "_image_ahash", lambda crop: next(seq))   # all unique
    monkeypatch.setattr(vision.extract, "ahash_distance", lambda a, b: 999)        # never a dup
    monkeypatch.setattr(vision, "describe_page", lambda crop: f"desc {next(seq)}")  # unique, no measure-sig


def test_figure_concepts_describes_all_without_budget(monkeypatch, tmp_path):
    # Baseline: with a generous budget, all 20 regions are described.
    _mock_figure_loop(monkeypatch, 20)
    monkeypatch.setenv("OKF_FIG_TIME_BUDGET_S", "9999")
    out = vision.figure_concepts("x.pdf", ["t"] * 20, image_dir=tmp_path, max_figures=120)
    assert len(out) == 20


def test_figure_concepts_time_budget_bounds_the_loop(monkeypatch, tmp_path):
    # A heavily-illustrated doc (107/107 figure pages) made the build run ~28 min and never
    # complete. The time budget must stop the vision pass early so the build always finalizes.
    _mock_figure_loop(monkeypatch, 50)
    monkeypatch.setattr(vision, "describe_page", lambda crop: (time.sleep(0.03) or "desc"))
    monkeypatch.setenv("OKF_FIG_TIME_BUDGET_S", "0.05")    # deadline after the first slow describe(s)
    out = vision.figure_concepts("x.pdf", ["t"] * 50, image_dir=tmp_path, max_figures=120)
    assert 0 < len(out) < 50, f"budget should bound the loop well under 50, got {len(out)}"


def test_make_vision_model_applies_output_cap(monkeypatch):
    monkeypatch.setattr(config, "OKF_VISION_MODEL", "Qwen3.5-4B-MLX-6.8bit-vision")
    vm = okfm._make_vision_model(max_tokens=768)
    assert vm.max_tokens == 768
    assert vm.model_name == "Qwen3.5-4B-MLX-6.8bit-vision"


def test_make_vision_model_uncapped_unset_returns_shared_model(monkeypatch):
    monkeypatch.setattr(config, "OKF_VISION_MODEL", "")
    assert okfm._make_vision_model() is okfm._model          # back-compat: no cap, unset => shared


def test_vision_model_for_caches_per_cap(monkeypatch):
    monkeypatch.setattr(config, "OKF_VISION_MODEL", "Qwen3.5-4B-MLX-6.8bit-vision")
    a = okfm._vision_model_for(768)
    b = okfm._vision_model_for(768)
    c = okfm._vision_model_for(2048)
    assert a is b and a is not c
    assert a.max_tokens == 768 and c.max_tokens == 2048


def test_describe_page_passes_desc_cap(monkeypatch):
    seen = {}
    monkeypatch.setattr(vision, "omlx_message",
                        lambda msg, *, max_tokens=None, model_name=None:
                        (seen.update(mt=max_tokens, model=model_name) or "ok"))
    monkeypatch.setenv("OKF_VISION_DESC_MAX_TOKENS", "512")
    out = vision.describe_page(b"\x89PNG\r\n")
    assert out == "ok" and seen["mt"] == 512
    assert seen["model"] == vision._desc_model_name()   # routed to the desc VLM, not the table one


def test_transcribe_table_passes_table_cap(monkeypatch):
    seen = {}
    monkeypatch.setattr(vision, "omlx_message",
                        lambda msg, *, max_tokens=None, model_name=None:
                        (seen.update(mt=max_tokens, model=model_name) or "x"))
    monkeypatch.setenv("OKF_VISION_TABLE_MAX_TOKENS", "1536")
    vision.transcribe_table(b"\x89PNG\r\n")
    assert seen["mt"] == 1536
    assert seen["model"] is None                        # table pass uses OKF_VISION_MODEL (default)


def test_describe_page_routes_to_desc_model_not_table_model(monkeypatch):
    # The routing fix: with OKF_VISION_MODEL set (Qwen for tables), describe_page must still go to
    # the desc model (OKF_VISION_DESC_MODEL or the 26B), NOT the table VLM.
    monkeypatch.setattr(config, "OKF_VISION_MODEL", "Qwen3.5-4B-MLX-6.8bit-vision")
    monkeypatch.setattr(config, "OKF_VISION_DESC_MODEL", "")
    assert vision._desc_model_name() == config.OMLX_MODEL          # → the 26B, not Qwen
    monkeypatch.setattr(config, "OKF_VISION_DESC_MODEL", "gemma-4-12B-it-8bit")
    assert vision._desc_model_name() == "gemma-4-12B-it-8bit"      # explicit override honoured


def _png(w, h):
    buf = _io.BytesIO()
    _Image.new("RGB", (w, h), (200, 200, 200)).save(buf, format="PNG")
    return buf.getvalue()


def test_fit_pixel_budget_downscales_oversize():
    out = vision._fit_pixel_budget(_png(2000, 2000), 1_003_520)   # 4.0M px -> must shrink
    w, h = _Image.open(_io.BytesIO(out)).size
    assert w * h <= 1_003_520


def test_fit_pixel_budget_noop_when_small():
    small = _png(800, 600)                                        # 0.48M px -> unchanged
    assert vision._fit_pixel_budget(small, 1_003_520) is small


def test_fit_pixel_budget_disabled_when_zero():
    big = _png(2000, 2000)
    assert vision._fit_pixel_budget(big, 0) is big


def test_describe_page_applies_pixel_budget(monkeypatch):
    seen = {}
    monkeypatch.setattr(vision, "omlx_message",
                        lambda msg, *, max_tokens=None, model_name=None: (seen.update(content=msg.content) or "ok"))
    # describe_page now uses its OWN (higher) budget knob; set it small here to force the downscale.
    monkeypatch.setenv("OKF_VISION_DESC_MAX_PIXELS", "1003520")
    vision.describe_page(_png(2000, 2000))
    # the data-uri image must be the downscaled one (smaller base64 than the 4M-px original)
    uri = next(p["image_url"]["url"] for p in seen["content"] if p["type"] == "image_url")
    assert len(uri) < len("data:image/png;base64," + __import__("base64").b64encode(_png(2000, 2000)).decode())


def test_describe_page_uses_higher_desc_budget_by_default(monkeypatch):
    # The describe path keeps a HIGHER resolution than the Qwen table path: default
    # OKF_VISION_DESC_MAX_PIXELS = 4_000_000 (≈2000×2000), NOT the ~1MP table budget.
    seen = {}
    monkeypatch.setattr(vision, "_fit_pixel_budget", lambda png, mp: (seen.update(mp=mp) or png))
    monkeypatch.setattr(vision, "omlx_message", lambda *a, **k: "ok")
    monkeypatch.delenv("OKF_VISION_DESC_MAX_PIXELS", raising=False)
    vision.describe_page(b"\x89PNG\r\n")
    assert seen["mp"] == 4_000_000


def test_transcribe_table_applies_qwen_pixel_budget(monkeypatch):
    # The aggressive ~1MP throttle is now ONLY on the Qwen table path (it had NONE before).
    seen = {}
    monkeypatch.setattr(vision, "_fit_pixel_budget", lambda png, mp: (seen.update(mp=mp) or png))
    monkeypatch.setattr(vision, "omlx_message", lambda *a, **k: "x")
    monkeypatch.delenv("OKF_VISION_MAX_PIXELS", raising=False)
    vision.transcribe_table(b"\x89PNG\r\n")
    assert seen["mp"] == 1_003_520


def test_figure_concepts_logs_vlm_failure(monkeypatch, tmp_path, caplog):
    """A VLM failure on every figure must log a offline_rag.okf WARNING and not raise.
    Covers: the per-region VLM-read except block + the high-failure-rate summary log."""
    import logging

    _mock_figure_loop(monkeypatch, 5)

    def _boom(_crop):
        raise RuntimeError("VLM down")

    # Override the describe_page stub that _mock_figure_loop set, so every VLM call fails.
    monkeypatch.setattr(vision, "describe_page", _boom)
    monkeypatch.setenv("OKF_FIG_TIME_BUDGET_S", "9999")

    with caplog.at_level(logging.WARNING, logger="offline_rag.okf"):
        out = vision.figure_concepts("x.pdf", ["t"] * 5, image_dir=tmp_path, max_figures=120)

    assert out == [], "all figures should be skipped when VLM fails"
    vlm_warns = [r for r in caplog.records if "VLM" in r.message and r.levelno >= logging.WARNING]
    assert vlm_warns, "expected at least one offline_rag.okf WARNING mentioning VLM"


def test_transcribe_handwriting_uses_qwen_default_and_cap(monkeypatch):
    # Handwriting/notes route to OKF_VISION_MODEL (Qwen, model_name=None default) — NOT the chat model
    # desc model — with its own token cap and the handwriting prompt.
    seen = {}
    monkeypatch.setattr(vision, "omlx_message",
                        lambda msg, *, max_tokens=None, model_name=None:
                        (seen.update(mt=max_tokens, model=model_name, content=msg.content) or "txt"))
    monkeypatch.setenv("OKF_VISION_HW_MAX_TOKENS", "1024")
    out = vision.transcribe_handwriting(b"\x89PNG\r\n")
    assert out == "txt" and seen["mt"] == 1024
    assert seen["model"] is None                          # Qwen via OKF_VISION_MODEL default
    prompt = next(p["text"] for p in seen["content"] if p["type"] == "text")
    assert "handschriftlich" in prompt.lower()            # the notes prompt, not the dimension one


def test_transcribe_handwriting_keeps_high_resolution(monkeypatch):
    # Small handwriting needs detail → high pixel budget (4M ≈ 2000×2000), not the ~1MP table throttle.
    seen = {}
    monkeypatch.setattr(vision, "_fit_pixel_budget", lambda png, mp: (seen.update(mp=mp) or png))
    monkeypatch.setattr(vision, "omlx_message", lambda *a, **k: "x")
    monkeypatch.delenv("OKF_VISION_HW_MAX_PIXELS", raising=False)
    vision.transcribe_handwriting(b"\x89PNG\r\n")
    assert seen["mp"] == 4_000_000


def test_figure_concepts_routes_image_only_to_handwriting(monkeypatch, tmp_path):
    # An image-only doc (phone photos) must transcribe via the Qwen handwriting path, NOT the chat model's
    # describe_page (whose dimension prompt mislabels notes and scrambled a flashcard's line order).
    _mock_figure_loop(monkeypatch, 3)
    monkeypatch.setattr(vision.extract, "is_image_only_pdf", lambda *a, **k: True)
    monkeypatch.setattr(vision, "describe_page", lambda crop: "DESC-should-not-be-used")
    monkeypatch.setattr(vision, "transcribe_handwriting", lambda crop: "HANDWRITING")
    monkeypatch.setenv("OKF_FIG_TIME_BUDGET_S", "9999")
    out = vision.figure_concepts("x.pdf", ["t"] * 3, image_dir=tmp_path, max_figures=120)
    assert out and all(c.body.startswith("HANDWRITING") for c in out)


def test_figure_concepts_born_digital_still_uses_describe(monkeypatch, tmp_path):
    # Regression guard: a NON-image-only doc keeps the describe_page route (image_only gate is off).
    _mock_figure_loop(monkeypatch, 2)
    monkeypatch.setattr(vision.extract, "is_image_only_pdf", lambda *a, **k: False)
    monkeypatch.setattr(vision, "transcribe_handwriting", lambda crop: "HANDWRITING-should-not-be-used")
    monkeypatch.setenv("OKF_FIG_TIME_BUDGET_S", "9999")
    out = vision.figure_concepts("x.pdf", ["t"] * 2, image_dir=tmp_path, max_figures=120)
    assert out and not any("HANDWRITING" in c.body for c in out)


def test_use_table_vlm_gates_table_route_on_scanned():
    # transcribe_table fixes SCANNED spec tables (FXSTD/I); on a BORN-DIGITAL doc a figure page
    # that merely looks table-ish is a DRAWING (the Multistrada „Maße" dimension diagram, full of
    # mm/inch numbers) and must read via describe_page — transcribe_table gave an empty grid there.
    table_caption = "Tabelle 1 Technische Daten"
    drawing_nums = "Maße " + " ".join([
        "1020", "990", "1565", "218", "2301", "1460", "1520", "386", "792", "1162", "478", "336",
        "40.16", "38.98", "61.61", "8.58", "90.59", "57.83", "59.84", "31.18", "45.75", "18.82",
        "13.23"]) + " mm in"
    for t in (table_caption, drawing_nums):
        assert vision._looks_like_table(t) is True            # both read table-ish
        assert vision._use_table_vlm(True, t) is True         # SCANNED → transcribe_table (FXSTD/I)
        assert vision._use_table_vlm(False, t) is False       # born-digital → describe_page (Multistrada fix)
    assert vision._use_table_vlm(True, "plain prose without any numbers at all") is False
