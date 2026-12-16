"""Die eine Stelle, an der das Sprachmodell gebaut wird.

`OmlxReasoningChat` ist ein ChatOpenAI, bei dem Chunks wegfallen, die nur aus einem Störwort
bestehen (Artefakte mancher Modelle). Genutzt für die Bildmodelle beim Einlesen; die strukturierten Antworten
laufen über pydantic-ai (offline_rag.gebunden).
"""
from langchain_core.outputs import ChatGenerationChunk
from langchain_openai import ChatOpenAI

from offline_rag.config import CHAT_API_KEY, CHAT_BASE_URL, CHAT_MODEL, OMLX_API_KEY, OMLX_BASE_URL

_STRAY_TOKENS = frozenset({"thought", "culle", "wrap"})

class OmlxReasoningChat(ChatOpenAI):
    def _convert_chunk_to_generation_chunk(
        self,
        chunk: dict,
        default_chunk_class: type,
        base_generation_info: dict | None,
    ) -> ChatGenerationChunk | None:
        gen = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info
        )
        if gen is not None and isinstance(gen.message.content, str):
            if gen.message.content.strip().lower() in _STRAY_TOKENS:
                gen.message.content = ""
        return gen


def make_model(max_tokens: int | None = None, model: str | None = None,
               timeout: float | None = None) -> OmlxReasoningChat:
    """Ohne `model` das Chat-Modell (CHAT_*); mit `model` ein Modell auf dem OMLX_*-Server
    (Bildmodelle beim Einlesen). `max_tokens` begrenzt eine Antwort, `timeout` eine Anfrage."""
    kwargs: dict = {}
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if timeout is not None:
        kwargs["timeout"] = timeout
    if model is None:
        model_id, base_url, api_key = CHAT_MODEL, CHAT_BASE_URL, CHAT_API_KEY
    else:
        model_id, base_url, api_key = model, OMLX_BASE_URL, OMLX_API_KEY
    return OmlxReasoningChat(
        model=model_id,
        base_url=base_url,
        api_key=api_key or "not-needed",
        temperature=0,
        stream_usage=True,
        **kwargs,
    )
