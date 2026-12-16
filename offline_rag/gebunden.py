"""Strukturierte Antworten über pydantic-ai, ohne JSON-Grammatik und ohne Ausgabegrenze.

Das Modell schreibt Text in einer festen Form (Antwort plus Angabezeilen); eine Auswertefunktion
macht daraus ein geprüftes pydantic-Modell (`TextOutput`). Passt die Form nicht, wirft sie
`ModelRetry`, und pydantic-ai fragt mit der Begründung nach. Das läuft auf jedem
OpenAI-kompatiblen Server gleich, ohne Sonderfeld.

Vorher: Server-Grammatik über `response_format` (Splash) bzw. `structured_outputs` (oMLX). Splash
übergeht das oMLX-Feld still (leere Antworten); mit Grammatik liefen Antworten, deren JSON das
Modell zerbrach (gerades " als Schlusszeichen von „…"), bis ans Kontextende.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Callable, TypeVar

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from pydantic_ai import Agent, AgentRunResultEvent, TextOutput  # noqa: E402
from pydantic_ai.messages import (ModelMessage, ModelRequest, ModelResponse,  # noqa: E402
                                  PartDeltaEvent, PartStartEvent, SystemPromptPart, TextPart,
                                  TextPartDelta, ThinkingPart, ThinkingPartDelta, ToolCallPart,
                                  ToolReturnPart, UserPromptPart)
from pydantic_ai.models.openai import OpenAIChatModel  # noqa: E402
from pydantic_ai.providers.openai import OpenAIProvider  # noqa: E402
from pydantic_ai.settings import ModelSettings  # noqa: E402

from offline_rag.config import CHAT_API_KEY, CHAT_BASE_URL, CHAT_MODEL  # noqa: E402

log = logging.getLogger("offline_rag.gebunden")

T = TypeVar("T", bound=BaseModel)

# Wie oft pydantic-ai bei falscher Form nachfragt.
WIEDERHOLUNGEN = int(os.getenv("STRUKTUR_WIEDERHOLUNGEN", "2"))

# Kein max_tokens: die Antwort endet, wenn das Modell fertig ist.
def stufe(denken) -> str:
    """Denkstufe aus Schalterwert: "aus", "auto" oder eine Stufe des Modells (low/high/xhigh …).
    True/False gelten als "auto"/"aus" (ältere Aufrufer)."""
    if denken is True:
        return "auto"
    if not denken or denken in ("aus", "none", "off"):
        return "aus"
    return str(denken)


def einstellungen(denken="aus") -> ModelSettings:
    """aus: Denken per Chat-Vorlage abgeschaltet (Standard, am schnellsten);
    auto: nichts mitschicken, das Modell denkt in seiner Standardstufe (wie „Auto“ bei Splash);
    sonst: `reasoning_effort` wie die Splash-Chatseite."""
    s = stufe(denken)
    if s == "aus":
        return ModelSettings(temperature=0,
                             extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    if s == "auto":
        return ModelSettings(temperature=0)
    return ModelSettings(temperature=0, extra_body={"reasoning_effort": s})


def denkstufen() -> dict:
    """Was das Modell an Denkstufen anbietet, aus /models des Servers (Splash meldet
    reasoning: {thinks, efforts, default}). Ohne Angabe: nur aus/auto."""
    import json
    import urllib.request
    try:
        req = urllib.request.Request(f"{CHAT_BASE_URL}/models",
                                     headers={"Authorization": f"Bearer {CHAT_API_KEY or 'x'}"})
        with urllib.request.urlopen(req, timeout=3) as r:
            daten = json.load(r).get("data") or []
        m = next((d for d in daten if d.get("id") == CHAT_MODEL), daten[0] if daten else {})
        r = m.get("reasoning") or {}
        return {"denkt": r.get("thinks", True), "stufen": list(r.get("efforts") or []),
                "standard": r.get("default")}
    except Exception:  # noqa: BLE001 — Server nicht erreichbar: einfache Auswahl
        return {"denkt": True, "stufen": [], "standard": None}


EINSTELLUNGEN = einstellungen()


def modell():
    """Das Chat-Modell auf dem lokalen Server (MODELL_URL / MODELL). In Tests ersetzbar."""
    return OpenAIChatModel(CHAT_MODEL, provider=OpenAIProvider(
        base_url=CHAT_BASE_URL, api_key=CHAT_API_KEY or "not-needed"))


def verlauf(msgs: list[BaseMessage]) -> list[ModelMessage]:
    """LangChain-Nachrichten (so baut die Suche den Kontext) in pydantic-ai-Nachrichten.
    System/Mensch/Werkzeugergebnis → Anfrage, Modell/Werkzeugaufruf → Antwort; aufeinander
    folgende Teile derselben Seite landen in einer Nachricht. Leere Modellnachrichten fallen weg."""
    out: list[ModelMessage] = []

    def anfrage(teil):
        if out and isinstance(out[-1], ModelRequest):
            out[-1] = ModelRequest(parts=[*out[-1].parts, teil])
        else:
            out.append(ModelRequest(parts=[teil]))

    def antwort(teile):
        if not teile:
            return
        if out and isinstance(out[-1], ModelResponse):
            out[-1] = ModelResponse(parts=[*out[-1].parts, *teile])
        else:
            out.append(ModelResponse(parts=teile))

    for m in msgs:
        text = m.content if isinstance(m.content, str) else str(m.content)
        if isinstance(m, SystemMessage):
            anfrage(SystemPromptPart(content=text))
        elif isinstance(m, ToolMessage):
            anfrage(ToolReturnPart(tool_name=m.name or "werkzeug", content=text,
                                   tool_call_id=m.tool_call_id))
        elif isinstance(m, AIMessage):
            teile = [TextPart(content=text)] if text.strip() else []
            teile += [ToolCallPart(tool_name=c["name"], args=c.get("args") or {},
                                   tool_call_id=c.get("id") or "") for c in m.tool_calls or []]
            antwort(teile)
        elif isinstance(m, HumanMessage):
            anfrage(UserPromptPart(content=text))
    return out


async def strukturiert(msgs: list[BaseMessage], auswerten: Callable[[str], T],
                       bei_text: Callable[[str], None] | None = None,
                       statistik: dict | None = None, denken="aus",
                       bei_denken: Callable[[str], None] | None = None) -> T:
    """Eine Anfrage; `auswerten` macht aus dem Antworttext das Ergebnis oder wirft ModelRetry.
    Mit `bei_text` wird gestreamt: es bekommt nach jedem Stück den bisherigen Rohtext des
    laufenden Versuchs (nach einer Nachfrage beginnt er wieder leer).
    `statistik` (optional) bekommt Zeitpunkte (perf_counter) `start`, `erstes` (erstes Textstück),
    `ende` und aus der Zählung des Servers `ein_token`, `aus_token`, `anfragen` (mit Nachfragen).
    `denken` ist die Denkstufe (stufe()); `bei_denken` bekommt dann beim Streamen den
    bisherigen Denktext des laufenden Versuchs (Splash liefert ihn als `reasoning_content`).
    Die letzte Nachricht muss eine Anfrage sein (Frage oder Anweisung). Fehler (Server weg, nach
    allen Wiederholungen keine gültige Form) gehen an den Aufrufer."""
    agent = Agent(modell(), output_type=TextOutput(auswerten), retries=WIEDERHOLUNGEN,
                  model_settings=einstellungen(denken))
    st = statistik if statistik is not None else {}
    st.update(start=time.perf_counter(), erstes=None)

    def abschluss(result):
        u = result.usage
        st.update(ende=time.perf_counter(), ein_token=u.input_tokens, aus_token=u.output_tokens,
                  anfragen=u.requests)
        return result.output

    if bei_text is None:
        return abschluss(await agent.run(message_history=verlauf(msgs)))
    roh = denk = ""
    async with agent.run_stream_events(message_history=verlauf(msgs)) as strom:
        async for ev in strom:
            text_neu = denk_neu = False
            if isinstance(ev, PartStartEvent):
                if ev.index == 0:                     # neue Modellantwort (auch nach Nachfrage)
                    text_neu, roh, denk = bool(roh), "", ""
                if isinstance(ev.part, TextPart):
                    roh += ev.part.content
                    text_neu = True
                elif isinstance(ev.part, ThinkingPart):
                    denk += ev.part.content or ""
                    denk_neu = True
            elif isinstance(ev, PartDeltaEvent):
                if isinstance(ev.delta, TextPartDelta):
                    roh += ev.delta.content_delta
                    text_neu = True
                elif isinstance(ev.delta, ThinkingPartDelta):
                    denk += ev.delta.content_delta or ""
                    denk_neu = True
            elif isinstance(ev, AgentRunResultEvent):
                return abschluss(ev.result)
            if st["erstes"] is None and (roh.strip() or denk.strip()):
                st["erstes"] = time.perf_counter()
            if denk_neu and bei_denken:
                bei_denken(denk)
            if text_neu:
                bei_text(roh)
    raise RuntimeError("Strom endete ohne Ergebnis")
