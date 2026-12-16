"""The okf subpackage's single model bridge. All internal model calls at ingest (schema
inference, vision page reads) go through here with thinking OFF."""
from __future__ import annotations

import os

from langchain_core.messages import BaseMessage, HumanMessage

from offline_rag.model import make_model  # re-exported for vision/chat construction

# The shared build-time model (schema inference). It MUST carry a request timeout: without one a
# hung oMLX call freezes ingest forever — a hang would leave the live build card stuck and never
# finalise to „Workspace bereit" (the card then lingers over the chat). The callers try/except, so
# a timeout just skips that step and the build completes.
_model = make_model(timeout=float(os.getenv("OKF_BUILD_CALL_TIMEOUT_S", "60")))
_NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}


def _make_vision_model(max_tokens: int | None = None, model_name: str | None = None):
    """A vision-call model. `model_name` routes to a specific VLM (used to send describe_page and
    transcribe_table to DIFFERENT models): None => OKF_VISION_MODEL (the table default); a string
    => that model; an empty string => the shared chat model. `max_tokens` bounds a single
    completion so a pathological page cannot run the VLM to the 16k ceiling. A per-call request
    timeout (OKF_FIG_CALL_TIMEOUT_S, default 90s) keeps a hung stream from blocking the loop."""
    import os
    from offline_rag.config import OKF_VISION_MODEL
    name = model_name if model_name is not None else (OKF_VISION_MODEL or None)
    if not name and max_tokens is None:
        return _model
    timeout = float(os.getenv("OKF_FIG_CALL_TIMEOUT_S", "90"))
    return make_model(model=name or None, max_tokens=max_tokens, timeout=timeout)


# _vision_model is intentionally retained: omlx_message imports it as a spec-mandated
# module-level constant; callers that need a capped instance use _vision_model_for() instead.
_vision_model = _make_vision_model()
_vision_models: dict[tuple, object] = {}


def _vision_model_for(max_tokens: int | None = None, model_name: str | None = None):
    """Cached vision model for a (model_name, output cap) pair (built once per distinct pair)."""
    key = (model_name, max_tokens)
    if key not in _vision_models:
        _vision_models[key] = _make_vision_model(max_tokens=max_tokens, model_name=model_name)
    return _vision_models[key]


def _stream_text(messages: list[BaseMessage], model=None) -> str:
    parts: list[str] = []
    for chunk in (model or _model).stream(messages, extra_body=_NO_THINK):
        if isinstance(chunk.content, str):
            parts.append(chunk.content)
    return "".join(parts)


def omlx_complete(prompt: str) -> str:
    """Single-prompt completion (used by build_hybrid.infer_schema)."""
    return _stream_text([HumanMessage(content=prompt)])


def omlx_message(message: BaseMessage, *, max_tokens: int | None = None,
                 model_name: str | None = None) -> str:
    """Stream one (possibly multimodal) message → text (used by vision.describe_page /
    transcribe_table). `model_name` routes to a specific VLM (describe_page passes
    OKF_VISION_DESC_MODEL; the table pass leaves it None → OKF_VISION_MODEL). Output-capped at
    max_tokens (cached per (model, cap))."""
    return _stream_text([message], model=_vision_model_for(max_tokens, model_name))
