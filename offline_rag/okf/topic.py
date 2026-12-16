"""Topic/identity derivation for image-only (photo/scan) okf docs. A photo doc has no text layer,
so its content lives entirely in the VLM figure-transcriptions; this derives a short topic from
them at ingest so identity questions are answerable, the briefing names the topic, and the doc is
named by it. Best-effort: returns None on any failure so callers fall back to generic behavior."""
from __future__ import annotations

import asyncio
import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage

from pydantic import BaseModel
from pydantic_ai import ModelRetry

from offline_rag import gebunden

log = logging.getLogger("offline_rag.okf")

class Thema(BaseModel):
    title: str
    summary: str = ""


_THEMA_ZEILE = re.compile(r"^[ \t*_`]*(TITEL|ZUSAMMENFASSUNG)[ \t*_`]*:[ \t*_`]*(.*)$",
                          re.IGNORECASE | re.MULTILINE)


def _thema_aus_text(text: str) -> Thema:
    werte = {m.group(1).upper(): m.group(2).strip() for m in _THEMA_ZEILE.finditer(text or "")}
    if not werte.get("TITEL"):
        raise ModelRetry("Es fehlt die Zeile TITEL. Antworte in genau zwei Zeilen:\n"
                         "TITEL: …\nZUSAMMENFASSUNG: …")
    return Thema(title=werte["TITEL"], summary=werte.get("ZUSAMMENFASSUNG", ""))


_MAX_CHARS = 6000  # cap the transcription context fed to the topic call

_SYSTEM = (
    "Du klassifizierst das THEMA eines Dokuments NUR aus den unten stehenden, bereits "
    "transkribierten Seiteninhalten. Erfinde NICHTS, das nicht im Text steht. Gib einen kurzen, "
    "lesbaren Titel (max. 80 Zeichen) und eine Zusammenfassung in 1–2 Sätzen, worum es geht. "
    "Antworte in genau zwei Zeilen:\nTITEL: …\nZUSAMMENFASSUNG: …")

# German identity/„about"-intent markers: a question with no content keywords that asks what the
# document/photos are ABOUT. Kept deliberately broad — a false positive only adds a small overview
# SystemMessage to the synthesis, which is harmless.
_IDENTITY_RE = re.compile(
    r"\b(worum|um was|über was|ueber was|worüber|worueber|um welches thema|welches thema|"
    r"überblick|ueberblick|was ist das für ein|was ist auf (den|dem) (foto|fotos|bild|bildern)|"
    r"was steht (in|im)|was zeigen die (fotos|bilder)|was zeigt das (foto|bild)|"
    r"zusammenfassung|worum geht|um was geht|"
    r"what is (this|it) about|what'?s (this|it) about|what'?s in|what is in)\b",
    re.IGNORECASE)


def is_identity_intent(question: str) -> bool:
    return bool(_IDENTITY_RE.search(question or ""))


def topic_greeting(title: str, pages: int, figures: int) -> str:
    """A concise, subject-line-style briefing: the derived topic + the doc's size. The full
    summary lives on the product/identity concept (for „Um was geht es?"), NOT in the greeting —
    the greeting is a Betreffzeile, not a paragraph."""
    return f"📄 **{title}** — {pages} Seiten · {figures} Abbildungen."


def derive_topic(transcriptions: list[str]) -> dict | None:
    """Eine strukturierte Anfrage über die Bildabschriften → {title, summary}, oder None.
    Über pydantic-ai (offline_rag.gebunden): zwei Textzeilen TITEL/ZUSAMMENFASSUNG, kein JSON.
    Blockierend — innerhalb asyncio.to_thread aufrufen (startet die Anfrage mit asyncio.run)."""
    text = "\n\n".join(t.strip() for t in (transcriptions or []) if t and t.strip())
    if not text.strip():
        return None
    msgs = [SystemMessage(content=_SYSTEM), HumanMessage(content=text[:_MAX_CHARS])]
    try:
        thema = asyncio.run(gebunden.strukturiert(msgs, _thema_aus_text))
    except Exception:  # noqa: BLE001 — best-effort: any failure → None → generic fallback
        log.warning("okf topic: derive_topic failed", exc_info=True)
        return None
    title = (thema.title or "").strip()
    if not title:
        return None
    return {"title": title[:80], "summary": (thema.summary or "").strip()}
