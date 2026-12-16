"""Arbeitsbereiche: Dokumente einlesen und Fragen beantworten, alles lokal.

Ein Arbeitsbereich ist ein Ordner unter `config.DATEN` (Standard `~/offline-rag-daten`).
Jedes eingelesene PDF wird darin ein OKF-Bündel (Markdown-Konzepte, Abbildungen, Index).
Fragen gehen über alle Dokumente des Bereichs.

Antwortweg: Anker über den Index, eine Kante weiter über die Verweise, eine Synthese durch das
Modell; findet sie nichts, ein deterministischer Stichwort-Rückfall.
"""
from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
import time
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from offline_rag import config, vault
from offline_rag.okf import graph_answer
from offline_rag.okf import retrieval_index as ri
from offline_rag.okf import topic
from offline_rag.okf import workspace as ws

log = logging.getLogger("offline_rag")

# Fragen, die ein Bild sehen wollen: Fotos werden unter den Ankern bevorzugt.
_BILD_WOERTER = ("bild", "foto", "abbildung", "zeig", "grafik", "diagramm", "skizze",
                 "illustration", "aussehen", "wie sieht", "anschauen", "ansehen")

_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")


def pfad(name: str) -> Path:
    """Ordner des Arbeitsbereichs `name` (Kleinbuchstaben, Ziffern, Bindestrich)."""
    if not _NAME.match(name):
        raise ValueError(f"ungültiger Name {name!r}: nur a-z, 0-9 und Bindestrich")
    return config.DATEN / name


def liste() -> list[dict]:
    """Alle Arbeitsbereiche mit ihren Dokumenten."""
    if not config.DATEN.exists():
        return []
    out = []
    for d in sorted(p for p in config.DATEN.iterdir() if p.is_dir() and _NAME.match(p.name)):
        out.append({"name": d.name, "bereit": (d / "index.md").exists(), "para": vault.para(d.name),
                    "dokumente": [x.name for x in ws._doc_dirs(d)],
                    "konzepte": ws.count_concepts(d), "abbildungen": ws.count_figures(d)})
    return out


def dokument_name(dateiname: str) -> str:
    stem = Path(dateiname).stem.lower()
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", stem)).strip("-") or "dokument"


def einlesen(name: str, dateien: list[tuple[str, bytes]], *, fortschritt=None) -> dict:
    """Liest PDFs (Dateiname, Bytes) in den Arbeitsbereich ein. Blockiert.

    Gleiche Datei noch einmal: wird übersprungen. Geänderte Datei mit gleichem Namen: ersetzt.
    `fortschritt(text)` bekommt kurze Meldungen. Gibt Zähler und Fehler zurück."""
    root = pfad(name)
    root.mkdir(parents=True, exist_ok=True)
    melde = fortschritt or (lambda _t: None)
    gebaut, uebersprungen, fehler = [], [], []
    belegt: dict[str, str] = {}
    for i, (dateiname, data) in enumerate(dateien, 1):
        basis = dokument_name(dateiname)
        sha = hashlib.sha256(data).hexdigest()
        slug = basis
        if belegt.get(slug) not in (None, sha):
            n = 2
            while belegt.get(f"{basis}-{n}") not in (None, sha) or (root / f"{basis}-{n}").exists():
                n += 1
            slug = f"{basis}-{n}"
        belegt[slug] = sha
        entscheidung = ws.version_decision(root, slug, sha)
        if entscheidung == "skip":
            melde(f"{dateiname}: unverändert, übersprungen")
            uebersprungen.append(slug)
            continue
        if entscheidung == "replace":
            ws.remove_doc(root, slug)
        vorsatz = f"Datei {i}/{len(dateien)} " if len(dateien) > 1 else ""
        letzte = {"phase": None}

        def phase(ph, *, k=None, n=None, _v=vorsatz):
            text = {"text": "Text und Konzepte", "figures": "Abbildungen lesen",
                    "tables": "Tabellen erkennen"}.get(ph, ph)
            if ph != letzte["phase"] or (k is not None and (k == n or k % 10 == 0)):
                letzte["phase"] = ph
                melde(f"{_v}{text}" + (f" ({k}/{n})" if n else ""))

        try:
            ws.build_doc_into_workspace(slug, data, root, progress=phase)
            gebaut.append(slug)
        except Exception as exc:  # noqa: BLE001 — ein kaputtes PDF hält die anderen nicht auf
            log.warning("Einlesen fehlgeschlagen: %s", dateiname, exc_info=True)
            fehler.append(f"{dateiname}: {exc}")
    melde("Index schreiben")
    ws.rewrite_index(root)
    vault.aktualisieren()
    return {"gebaut": gebaut, "uebersprungen": uebersprungen, "fehler": fehler,
            "konzepte": ws.count_concepts(root), "abbildungen": ws.count_figures(root)}


def entfernen(name: str, slug: str) -> None:
    root = pfad(name)
    ws.remove_doc(root, slug)
    ws.rewrite_index(root)
    vault.aktualisieren()


@dataclass
class Antwort:
    text: str                       # Antwort mit Quellenangaben (Markdown)
    gefunden: bool                  # False: das Modell fand im Dokument nichts Passendes
    konzepte: list[str] = field(default_factory=list)
    rueckfall: bool = False         # True: Stichwort-Rückfall wurde gebraucht
    statistik: dict = field(default_factory=dict)   # siehe _statistik


def _statistik(t0: float, laeufe: list[dict]) -> dict:
    """Kennzahlen einer Frage aus den Synthese-Läufen (gebunden.strukturiert):
    ttft_s = Frage bis erstes Wort (inkl. Suche), tok_s = Antwort-Token je Sekunde Erzeugung,
    token = Antwort-Token, kontext = Eingabe-Token, anfragen = Modellaufrufe, gesamt_s."""
    ende = time.perf_counter()
    erstes = next((l["erstes"] for l in laeufe if l.get("erstes")), None)
    aus = sum(l.get("aus_token") or 0 for l in laeufe)
    erzeugung = sum(l["ende"] - (l.get("erstes") or l["start"]) for l in laeufe if l.get("ende"))
    return {
        "ttft_s": round(erstes - t0, 2) if erstes else None,
        "tok_s": round(aus / erzeugung, 1) if aus and erzeugung > 0 else None,
        "token": aus,
        "kontext": sum(l.get("ein_token") or 0 for l in laeufe),
        "anfragen": sum(l.get("anfragen") or 0 for l in laeufe),
        "gesamt_s": round(ende - t0, 2),
    }


def _ueberblick(root: Path) -> SystemMessage | None:
    """Produkt-Überblick aller Dokumente, für Fragen wie „Worum geht es?“."""
    teile = []
    for prod in sorted(root.glob("*/product/*.md")):
        try:
            body = prod.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if not body:
            continue
        meta = ws.doc_meta(root, prod.parent.parent.name)
        summary = ((meta or {}).get("topic_summary") or "").strip()
        if summary and summary not in body:
            body = f"{body}\n\n{summary}"
        teile.append(body)
    if not teile:
        return None
    return SystemMessage(content="Dokument-Überblick (für Identitäts-/Themenfragen):\n\n"
                         + "\n\n".join(teile))


async def fragen(name: str, frage: str, verlauf: list | None = None, bei_text=None,
                 denken="aus", bei_denken=None) -> Antwort:
    """Beantwortet `frage` über alle Dokumente des Arbeitsbereichs.

    `verlauf`: frühere HumanMessage/AIMessage dieses Gesprächs (ohne die aktuelle Frage).
    `bei_text`: optional, bekommt beim Streamen den bisherigen Antworttext; beim Rückfall auf die
    Stichwortsuche beginnt er wieder von vorn. `denken`: Denkstufe (aus, auto, low, high, …),
    `bei_denken` bekommt den bisherigen Denktext (beim Rückfall beginnt auch er neu)."""
    t0 = time.perf_counter()
    laeufe: list[dict] = []
    root = pfad(name)
    if not (root / "index.md").exists():
        return Antwort("Dieser Arbeitsbereich ist leer. Bitte zuerst ein PDF einlesen.", False)
    convo = [m for m in (verlauf or []) if isinstance(m, (HumanMessage, AIMessage)) and m.content]
    convo.append(HumanMessage(content=frage))
    bild = any(w in frage.lower() for w in _BILD_WOERTER)

    entries = ri.load_workspace_index(root)
    page_index = {e["path"]: e["page"] + 1 for e in entries if isinstance(e.get("page"), int)}
    docs = [d.name for d in ws._doc_dirs(root)]
    msgs = graph_answer.build_graph_answer_messages(root, frage, convo, image_intent=bild,
                                                    entries=entries)
    if topic.is_identity_intent(frage):
        ov = _ueberblick(root)
        if ov is not None:
            msgs = [ov, *msgs]

    laeufe.append({})
    data = await ws.synthesize(msgs, question=frage, docs=docs, bei_text=bei_text,
                               statistik=laeufe[-1], denken=denken, bei_denken=bei_denken)
    rueckfall = False
    if not data.answer_found:
        rueckfall = True
        msgs = graph_answer.build_grep_answer_messages(root, frage, convo, entries=entries)
        laeufe.append({})
        data = await ws.synthesize(msgs, question=frage, docs=docs, bei_text=bei_text,
                                   statistik=laeufe[-1], letzte=True, denken=denken,
                                   bei_denken=bei_denken)

    touched = ws.concepts_touched(msgs)
    if not (data.answer or "").strip():
        return Antwort("Ich konnte dazu gerade keine saubere Antwort erzeugen. Bitte stelle die "
                       "Frage neu oder etwas konkreter.", False, touched, rueckfall,
                       _statistik(t0, laeufe))
    text = ws.build_answer_with_sources(data, name, root, touched, page_index=page_index)
    return Antwort(text, bool(data.answer_found), touched, rueckfall, _statistik(t0, laeufe))

