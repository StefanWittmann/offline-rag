import urllib.error
import urllib.request

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from offline_rag import gebunden
from offline_rag.config import CHAT_API_KEY, CHAT_BASE_URL
from offline_rag.okf import workspace as ws
from offline_rag.okf.answer import OkfAnswer


class _Modell:
    """Ersetzt den Server: gibt der Reihe nach die Texte zurück und merkt sich jede Anfrage."""

    def __init__(self, *antworten):
        self.antworten = list(antworten)
        self.anfragen = []

    def __call__(self, msgs, info):
        self.anfragen.append(msgs)
        return ModelResponse(parts=[TextPart(self.antworten.pop(0))])


def _einsetzen(monkeypatch, *antworten) -> _Modell:
    m = _Modell(*antworten)
    monkeypatch.setattr(gebunden, "modell", lambda: FunctionModel(m))
    return m


def _text(anfragen) -> str:
    return "\n".join(str(getattr(p, "content", "")) for msg in anfragen for p in msg.parts)


async def test_synthesize_returns_validated_okfanswer(monkeypatch):
    _einsetzen(monkeypatch, 'Hallo „Welt".\n\nGEFUNDEN: ja\nKONZEPTE: doc/sections/a.md\nABBILDUNGEN:')
    data = await ws.synthesize([HumanMessage(content="x")])
    assert data == OkfAnswer(answer='Hallo „Welt".', cited_concepts=["doc/sections/a.md"])


async def test_synthesize_tolerates_markdown_around_lines(monkeypatch):
    _einsetzen(monkeypatch, 'ok.\n**GEFUNDEN:** nein\n**KONZEPTE:**\n- `d/a.md`\n- d/b.md\n'
                            'ABBILDUNGEN: leer')
    data = await ws.synthesize([HumanMessage(content="x")])
    assert (data.answer, data.answer_found, data.cited_concepts) == ("ok.", False, ["d/a.md", "d/b.md"])


async def test_synthesize_retries_invalid_json_with_feedback(monkeypatch):
    m = _einsetzen(monkeypatch, "ohne Zeilen", "zweiter Versuch\nGEFUNDEN: ja\nKONZEPTE:\nABBILDUNGEN:")
    data = await ws.synthesize([HumanMessage(content="x")])
    assert data.answer == "zweiter Versuch"
    assert len(m.anfragen) == 2
    assert "GEFUNDEN" in _text(m.anfragen[1][-1:])            # Begründung geht zurück


async def test_synthesize_gives_up_to_empty_answer(monkeypatch):
    _einsetzen(monkeypatch, *["ohne Zeilen"] * (gebunden.WIEDERHOLUNGEN + 1))
    data = await ws.synthesize([HumanMessage(content="x")])
    assert data.answer == ""          # leer → der Aufrufer zeigt „keine saubere Antwort“


async def test_synthesize_survives_server_error(monkeypatch):
    def boom(msgs, info):
        raise RuntimeError("Server weg")
    monkeypatch.setattr(gebunden, "modell", lambda: FunctionModel(boom))
    assert (await ws.synthesize([HumanMessage(content="x")])).answer == ""


async def test_synthesize_anchors_to_current_question(monkeypatch):
    # Regression for the context-bleed: when a prior turn went unanswered, the synthesis answered
    # THAT earlier question in the next turn. It must be anchored to the CURRENT question only.
    m = _einsetzen(monkeypatch, 'ok.\nGEFUNDEN: ja\nKONZEPTE:\nABBILDUNGEN:')
    history = [HumanMessage(content="Welcher Hersteller?"), AIMessage(content="keine Angaben")]
    await ws.synthesize(history, question="Zeig mir ein Foto vom Motorrad")
    blob = _text(m.anfragen[0])
    assert "Zeig mir ein Foto vom Motorrad" in blob          # the current question is named
    assert "frühere" in blob.lower()                          # …and earlier questions excluded


async def test_synthesize_passes_doc_presence_to_model(monkeypatch):
    m = _einsetzen(monkeypatch, 'ok.\nGEFUNDEN: ja\nKONZEPTE:\nABBILDUNGEN:')
    await ws.synthesize([HumanMessage(content="x")], question="über was geht es?",
                        docs=["scammer-agent"])
    assert "scammer-agent" in _text(m.anfragen[0])


async def test_synthesize_sends_tool_results_and_no_token_cap(monkeypatch):
    m = _einsetzen(monkeypatch, 'ok.\nGEFUNDEN: ja\nKONZEPTE:\nABBILDUNGEN:')
    msgs = [HumanMessage(content="Frage"),
            AIMessage(content="", tool_calls=[{"name": "find_relevant_concepts", "args": {},
                                               "id": "t1"}]),
            ToolMessage(name="find_relevant_concepts", tool_call_id="t1", content="KONTEXT 2301 mm"),
            AIMessage(content="")]
    await ws.synthesize(msgs, question="Frage")
    assert "KONTEXT 2301 mm" in _text(m.anfragen[0])
    assert "max_tokens" not in gebunden.EINSTELLUNGEN
    assert gebunden.EINSTELLUNGEN["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False


def test_verlauf_maps_roles():
    from pydantic_ai.messages import ModelRequest, ModelResponse as R
    from langchain_core.messages import SystemMessage
    out = gebunden.verlauf([SystemMessage(content="S"), HumanMessage(content="F"),
                            AIMessage(content="", tool_calls=[{"name": "w", "args": {}, "id": "t"}]),
                            ToolMessage(name="w", tool_call_id="t", content="E"),
                            AIMessage(content=""), HumanMessage(content="A")])
    assert [type(x) for x in out] == [ModelRequest, R, ModelRequest]
    assert [type(p).__name__ for p in out[2].parts] == ["ToolReturnPart", "UserPromptPart"]


def _server_erreichbar() -> bool:
    try:
        req = urllib.request.Request(f"{CHAT_BASE_URL}/models",
                                     headers={"Authorization": f"Bearer {CHAT_API_KEY or 'x'}"})
        urllib.request.urlopen(req, timeout=3)
        return True
    except (urllib.error.URLError, OSError):
        return False


@pytest.mark.skipif(not _server_erreichbar(), reason="Modellserver nicht erreichbar")
async def test_synthesize_live_is_clean():
    msgs = [HumanMessage(content=(
        "KONTEXT: Husqvarna 701 Supermoto, Bedienungsanleitung Modelljahr 2024.\n"
        "FRAGE: Nenne Hersteller, Modell und Baujahr in einem Satz."))]
    data = await ws.synthesize(msgs)
    assert data.answer and "GEFUNDEN" not in data.answer
    assert "Husqvarna" in data.answer


def test_synth_instruction_names_present_docs_and_forbids_no_doc_claim():
    # Bug 3: with a doc loaded but thin retrieval, the synthesis used to claim „keine Dokumente
    # hochgeladen" (looks like ingest failed). When docs are passed, the instruction must name them
    # and forbid the no-document claim, telling the model to say it found nothing on THIS question.
    instr = ws._synth_instruction("über was geht es?", docs=["scammer-agent"])
    low = instr.lower()
    assert "scammer-agent" in instr           # the present doc is named for grounding
    assert "niemals" in low                    # …and a forbiddance clause
    assert "hochgeladen" in low                # specifically forbids the false „no doc uploaded"


def test_synth_instruction_without_docs_is_unchanged():
    # No docs passed (back-compat / non-chat callers) → no doc-presence clause appended.
    instr = ws._synth_instruction("über was geht es?")
    assert "hochgeladen" not in instr.lower()


def test_synth_instruction_asks_for_text_form_not_json():
    instr = ws._synth_instruction("x")
    assert "GEFUNDEN:" in instr and "KONZEPTE:" in instr and "ABBILDUNGEN:" in instr
    assert "`answer`" not in instr and "`cited_" not in instr


def test_synth_instruction_forbids_unsupported_figure_claim():
    instr = ws._synth_instruction("Gibt es ein Bild?")
    low = instr.lower()
    assert "abbildung" in low
    # the clause must tie a figure claim to a retrieved figures/ concept
    assert "figures/" in instr or "abgerufen" in low or "tool-ergebnis" in low
    assert "behaupte nicht" in instr.lower()   # distinctive to the no-figure-claim clause (gates THIS task)


def test_sichtbar_gefunden_vorn_und_nein_wird_nicht_gezeigt():
    from offline_rag.okf.answer import sichtbar
    assert sichtbar("GEFUN") == ""
    assert sichtbar("GEFUNDEN: ja\nDie Län") == "Die Län"
    assert sichtbar("GEFUNDEN: nein\nDazu steht nichts im Dokument.") == ""   # Rückfall folgt
    assert sichtbar("GEFUNDEN: nein\nDazu nichts.", nein_zeigen=True) == "Dazu nichts."
    assert sichtbar("GEFUNDEN: ja\nText\n- **") == "Text"            # nur Formatzeichen: warten


def test_aus_text_gefunden_vorn():
    from offline_rag.okf.answer import aus_text
    a = aus_text('GEFUNDEN: nein\nDazu „nichts".\nKONZEPTE: d/a.md\nABBILDUNGEN:')
    assert (a.answer_found, a.answer, a.cited_concepts) == (False, 'Dazu „nichts".', ["d/a.md"])


def test_sichtbar_haelt_angabezeilen_zurueck():
    from offline_rag.okf.answer import sichtbar
    assert sichtbar("Die Länge ist 2301 mm.\nGEFUNDEN: ja\nKONZEPTE: a/b.md") == "Die Länge ist 2301 mm."
    assert sichtbar("Die Länge ist 2301 mm.\nGEF") == "Die Länge ist 2301 mm."      # angefangen
    assert sichtbar("Die Länge ist 2301 mm.\n**KONZ") == "Die Länge ist 2301 mm."
    assert sichtbar("Die Länge ist\n2301 mm") == "Die Länge ist\n2301 mm"          # normaler Text


async def test_synthesize_streams_visible_text_and_restarts_after_retry(monkeypatch):
    antworten = iter(["kaputt ohne Zeilen", "Hallo Welt.\nGEFUNDEN: ja\nKONZEPTE:\nABBILDUNGEN:"])

    async def strom(msgs, info):
        text = next(antworten)
        for i in range(0, len(text), 4):
            yield text[i:i + 4]
    monkeypatch.setattr(gebunden, "modell", lambda: FunctionModel(stream_function=strom))
    gesehen = []
    data = await ws.synthesize([HumanMessage(content="x")], bei_text=gesehen.append)
    assert data.answer == "Hallo Welt."
    assert "kaputt ohne Zeilen" in gesehen                    # erster Versuch wurde gezeigt
    assert gesehen[-1] == "Hallo Welt."                       # …dann neu begonnen, ohne Angabezeilen
    assert not any("GEFUNDEN" in s for s in gesehen)


async def test_synthesize_streams_thinking_separately(monkeypatch):
    from pydantic_ai.models.function import DeltaThinkingPart
    gesendet = {}

    async def strom(msgs, info):
        gesendet["settings"] = info.model_settings
        for stueck in ["Ich prüfe ", "die Tabelle."]:
            yield {0: DeltaThinkingPart(content=stueck)}
        for stueck in ["GEFUNDEN: ja\n", "Die Länge ist 2301 mm.", "\nKONZEPTE: d/a.md\nABBILDUNGEN:"]:
            yield stueck
    monkeypatch.setattr(gebunden, "modell", lambda: FunctionModel(stream_function=strom))
    texte, denken = [], []
    data = await ws.synthesize([HumanMessage(content="x")], bei_text=texte.append,
                               denken="high", bei_denken=denken.append)
    assert data.answer == "Die Länge ist 2301 mm."
    assert denken[-1] == "Ich prüfe die Tabelle."
    assert texte[-1] == "Die Länge ist 2301 mm." and not any("prüfe" in s for s in texte)
    assert gesendet["settings"]["extra_body"] == {"reasoning_effort": "high"}


def test_denken_ist_von_sich_aus_aus():
    assert gebunden.einstellungen()["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False


def test_denkstufen_wie_splash():
    assert gebunden.stufe(True) == "auto" and gebunden.stufe(False) == "aus"
    assert gebunden.stufe("none") == "aus" and gebunden.stufe("xhigh") == "xhigh"
    assert "extra_body" not in gebunden.einstellungen("auto")            # Standard des Modells
    assert gebunden.einstellungen("low")["extra_body"] == {"reasoning_effort": "low"}


def test_denkstufen_vom_server(monkeypatch):
    import io
    import json
    import urllib.request
    antwort = {"data": [{"id": gebunden.CHAT_MODEL, "reasoning": {
        "thinks": True, "efforts": ["low", "high", "xhigh"], "default": "high"}}]}
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda *a, **k: io.BytesIO(json.dumps(antwort).encode()))
    assert gebunden.denkstufen() == {"denkt": True, "stufen": ["low", "high", "xhigh"],
                                     "standard": "high"}
