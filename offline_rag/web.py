"""Schlanke lokale Chat-Seite: Arbeitsbereich wählen, PDFs einlesen, Fragen stellen.

Start: `uv run offline-rag web` → http://127.0.0.1:8765. Keine Datenbank, kein Internet:
die Seite lädt nichts von außen, alles liegt unter `config.DATEN`.
"""
from __future__ import annotations

import asyncio
import json
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from offline_rag import arbeitsbereich as ab
from offline_rag import vault

app = FastAPI(title="offline-rag")
SEITE = Path(__file__).resolve().parent / "seite.html"
# Gleicher Stack wie die Splash-Chat-Seite: eine HTML-Datei, markdown-it und highlight.js lokal.
app.mount("/statisch", StaticFiles(directory=Path(__file__).resolve().parent / "statisch"), name="statisch")

# Einlese-Aufträge laufen im Hintergrund-Thread; die Seite fragt den Stand ab.
_auftraege: dict[str, dict] = {}
_sperre = threading.Lock()   # ein Einlesen zur Zeit: das Modell rechnet ohnehin nacheinander


def _bereich(name: str) -> Path:
    try:
        return ab.pfad(name)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/", response_class=HTMLResponse)
def seite() -> str:
    return SEITE.read_text(encoding="utf-8")


@app.get("/api/bereiche")
def bereiche() -> list[dict]:
    return ab.liste()


@app.post("/api/bereiche/{name}/einlesen")
async def einlesen(name: str, dateien: list[UploadFile] = File(...)) -> dict:
    _bereich(name)
    daten = []
    for d in dateien:
        if not (d.filename or "").lower().endswith(".pdf"):
            raise HTTPException(400, f"nur PDF: {d.filename}")
        daten.append((d.filename, await d.read()))
    aid = uuid.uuid4().hex[:10]
    auftrag = {"fertig": False, "meldungen": [], "ergebnis": None}
    _auftraege[aid] = auftrag

    def arbeit() -> None:
        with _sperre:
            try:
                auftrag["ergebnis"] = ab.einlesen(name, daten,
                                                  fortschritt=auftrag["meldungen"].append)
            except Exception as exc:  # noqa: BLE001
                auftrag["ergebnis"] = {"fehler": [str(exc)]}
            auftrag["fertig"] = True

    threading.Thread(target=arbeit, daemon=True).start()
    return {"auftrag": aid}


@app.get("/api/auftraege/{aid}")
def auftrag(aid: str) -> dict:
    if aid not in _auftraege:
        raise HTTPException(404, "unbekannter Auftrag")
    return _auftraege[aid]


class Frage(BaseModel):
    frage: str
    verlauf: list[dict] = []   # [{"rolle": "du"|"rag", "text": "..."}]
    denken: bool | str = "aus"  # Denkstufe: aus, auto oder eine Stufe des Modells (Seite)


@app.post("/api/bereiche/{name}/fragen")
async def fragen(name: str, f: Frage) -> dict:
    _bereich(name)
    verlauf = [HumanMessage(content=m["text"]) if m.get("rolle") == "du"
               else AIMessage(content=m["text"]) for m in f.verlauf[-12:] if m.get("text")]
    antwort = await ab.fragen(name, f.frage, verlauf, denken=f.denken)
    return {"text": antwort.text, "gefunden": antwort.gefunden, "konzepte": antwort.konzepte,
            "statistik": antwort.statistik}


@app.post("/api/bereiche/{name}/fragen/strom")
async def fragen_strom(name: str, f: Frage) -> StreamingResponse:
    """Wie /fragen, aber gestreamt als NDJSON: {"t":"denken","text":bisher} beim Denken,
    {"t":"text","text":bisher} während der Antwort
    (bisheriger Text, nicht nur das neue Stück: so wirkt ein Neubeginn nach Nachfrage oder Rückfall
    von selbst), am Ende {"t":"fertig",…} mit Quellen, oder {"t":"fehler","text":…}."""
    _bereich(name)
    verlauf = [HumanMessage(content=m["text"]) if m.get("rolle") == "du"
               else AIMessage(content=m["text"]) for m in f.verlauf[-12:] if m.get("text")]
    schlange: asyncio.Queue = asyncio.Queue()

    def zeile(obj: dict) -> str:
        return json.dumps(obj, ensure_ascii=False) + "\n"

    async def lauf():
        try:
            a = await ab.fragen(name, f.frage, verlauf, denken=f.denken,
                                bei_text=lambda s: schlange.put_nowait({"t": "text", "text": s}),
                                bei_denken=lambda s: schlange.put_nowait({"t": "denken", "text": s}))
            await schlange.put({"t": "fertig", "text": a.text, "gefunden": a.gefunden,
                                "konzepte": a.konzepte, "statistik": a.statistik,
                                "rueckfall": a.rueckfall})
        except Exception as exc:  # noqa: BLE001 — an die Seite melden statt abbrechen
            await schlange.put({"t": "fehler", "text": str(exc) or type(exc).__name__})

    async def strom():
        aufgabe = asyncio.create_task(lauf())
        letzter: dict = {}
        try:
            while True:
                ev = await schlange.get()
                if ev["t"] in ("text", "denken"):
                    if ev["text"] == letzter.get(ev["t"]):
                        continue
                    letzter[ev["t"]] = ev["text"]
                yield zeile(ev)
                if ev["t"] not in ("text", "denken"):
                    break
        finally:
            if not aufgabe.done():
                aufgabe.cancel()

    return StreamingResponse(strom(), media_type="application/x-ndjson")


@app.get("/api/denkstufen")
def denkstufen() -> dict:
    """Denkstufen des geladenen Modells (vom Modellserver), für die Auswahl auf der Seite."""
    from offline_rag import gebunden
    return gebunden.denkstufen()


class Para(BaseModel):
    para: str


@app.put("/api/bereiche/{name}/para")
def para(name: str, p: Para) -> dict:
    _bereich(name)
    try:
        vault.para_setzen(name, p.para)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"ok": True}


class Gespraech(BaseModel):
    titel: str = ""
    verlauf: list[dict]   # [{"rolle": "du"|"rag", "text": ..., "konzepte": [...]}]


@app.post("/api/bereiche/{name}/gespraeche")
def gespraech(name: str, g: Gespraech) -> dict:
    _bereich(name)
    paare, frage = [], None
    for m in g.verlauf:
        if m.get("rolle") == "du":
            frage = m.get("text", "")
        elif frage is not None:
            paare.append((frage, m.get("text", ""), m.get("konzepte") or []))
            frage = None
    try:
        ziel = vault.gespraech_speichern(name, paare, g.titel)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"datei": str(ziel.relative_to(vault.config.DATEN))}


@app.delete("/api/bereiche/{name}/dokumente/{slug}")
def entfernen(name: str, slug: str) -> dict:
    if not (_bereich(name) / slug).is_dir():
        raise HTTPException(404, "Dokument nicht gefunden")
    ab.entfernen(name, slug)
    return {"ok": True}


@app.get("/api/okf-images/{name}/{rel:path}")
def bild(name: str, rel: str) -> FileResponse:
    root = _bereich(name).resolve()
    ziel = (root / rel).resolve()
    if not ziel.is_relative_to(root) or not ziel.is_file():
        raise HTTPException(404, "Bild nicht gefunden")
    return FileResponse(ziel)
