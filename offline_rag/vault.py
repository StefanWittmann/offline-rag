"""Der Datenordner als Obsidian-Vault, geordnet nach PARA.

Aufbau von `config.DATEN` (in Obsidian als Vault öffnen):

    Start.md                     Übersicht nach PARA: Projekte, Bereiche, Ressourcen, Archiv
    <arbeitsbereich>/            ein Arbeitsbereich mit seinen Dokumenten (OKF-Bündel)
        index.md                 Liste der Dokumente
        .offline-rag.json        PARA-Einordnung
        <dokument>/...           Konzepte mit Obsidian-Verweisen [[dokument/pfad|Titel]]
    Gespräche/<arbeitsbereich>/  gespeicherte Fragen und Antworten (Rückkanal)
    .obsidian/graph.json         Farbgruppen je Konzeptart für die Graph-Ansicht

PARA (Tiago Forte): Projekte haben ein Ziel und ein Ende, Bereiche werden dauerhaft gepflegt,
Ressourcen sind Nachschlagewissen, Archiv ist alles Ruhende. Neue Arbeitsbereiche starten als
Ressource, weil eingelesene Handbücher meist Nachschlagewissen sind.

Gespräche liegen bewusst außerhalb der Arbeitsbereiche: die Suche liest jede Markdown-Datei im
Ordner eines Arbeitsbereichs, gespeicherte Antworten würden sonst als Dokumentinhalt zählen.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from offline_rag import config

PARA = {"projekte": "Projekte", "bereiche": "Bereiche", "ressourcen": "Ressourcen", "archiv": "Archiv"}
STANDARD = "ressourcen"
GESPRAECHE = "Gespräche"
_META = ".offline-rag.json"
_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")

# Graph-Ansicht: eine Farbe je Konzeptart (Ordnername im Bündel), dazu Gespräche und Übersichten.
_FARBGRUPPEN = [
    ("path:product", 0x2F5D50), ("path:sections", 0x4A7FB5), ("path:figures", 0xD9822B),
    ("path:tables", 0x8E5BB5), ("path:releases", 0x6B8E23), (f'path:"{GESPRAECHE}"', 0xC0392B),
    ("file:index OR file:Start", 0x7F7F7F),
]


def _meta_pfad(name: str) -> Path:
    return config.DATEN / name / _META


def para(name: str) -> str:
    try:
        wert = json.loads(_meta_pfad(name).read_text(encoding="utf-8")).get("para")
    except (OSError, ValueError):
        wert = None
    return wert if wert in PARA else STANDARD


def para_setzen(name: str, kategorie: str) -> None:
    if kategorie not in PARA:
        raise ValueError(f"PARA-Kategorie muss eine von {', '.join(PARA)} sein")
    if not _NAME.match(name) or not (config.DATEN / name).is_dir():
        raise ValueError(f"Arbeitsbereich {name!r} gibt es nicht")
    p = _meta_pfad(name)
    try:
        meta = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    meta["para"] = kategorie
    p.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    aktualisieren()


def _bereiche() -> list[Path]:
    if not config.DATEN.exists():
        return []
    return sorted(p for p in config.DATEN.iterdir() if p.is_dir() and _NAME.match(p.name))


def _dokumente(b: Path) -> list[str]:
    return sorted(d.name for d in b.iterdir() if d.is_dir() and (d / "index.md").exists())


def obsidian_einrichten() -> None:
    """Legt `.obsidian/graph.json` mit Farbgruppen an, wenn es noch keine gibt."""
    o = config.DATEN / ".obsidian"
    g = o / "graph.json"
    if g.exists():
        return
    o.mkdir(parents=True, exist_ok=True)
    g.write_text(json.dumps({
        "colorGroups": [{"query": q, "color": {"a": 1, "rgb": rgb}} for q, rgb in _FARBGRUPPEN],
        "showAttachments": False, "hideUnresolved": True,
    }, indent=2) + "\n", encoding="utf-8")


def aktualisieren() -> Path:
    """Schreibt `Start.md`: alle Arbeitsbereiche nach PARA, mit Dokumenten und letzten Gesprächen."""
    config.DATEN.mkdir(parents=True, exist_ok=True)
    obsidian_einrichten()
    nach: dict[str, list[Path]] = {k: [] for k in PARA}
    for b in _bereiche():
        nach[para(b.name)].append(b)
    zeilen = ["---", "type: uebersicht", "---", "", "# Start", "",
              "Alle Arbeitsbereiche nach PARA. Geschrieben von offline-rag, Änderungen hier werden "
              "überschrieben.", ""]
    for k, titel in PARA.items():
        zeilen += [f"## {titel}", ""]
        if not nach[k]:
            zeilen += ["_leer_", ""]
            continue
        for b in nach[k]:
            doks = _dokumente(b)
            zeilen.append(f"- [[{b.name}/index|{b.name}]] · {len(doks)} Dokument(e)")
            zeilen += [f"    - [[{b.name}/{d}/index|{d}]]" for d in doks]
            gespr = sorted((config.DATEN / GESPRAECHE / b.name).glob("*.md"), reverse=True)[:5]
            zeilen += [f"    - Gespräch: [[{GESPRAECHE}/{b.name}/{g.stem}|{g.stem}]]" for g in gespr]
        zeilen.append("")
    ziel = config.DATEN / "Start.md"
    ziel.write_text("\n".join(zeilen), encoding="utf-8")
    return ziel


def _verweis(bereich: str, pfad: str) -> str:
    """Konzeptpfad aus der Antwort (`dokument/sections/x.md`) als Obsidian-Verweis."""
    rel = pfad.lstrip("/")
    rel = rel[:-3] if rel.endswith(".md") else rel
    return f"[[{bereich}/{rel}|{rel.split('/')[-1]}]]"


def gespraech_speichern(bereich: str, verlauf: list[tuple[str, str]], titel: str = "") -> Path:
    """Speichert ein Gespräch als Notiz: `verlauf` = [(frage, antwort_markdown[, konzepte]), …].
    Die Antwort-Konzepte werden als Obsidian-Verweise angehängt, damit das Gespräch im Graph
    mit seinen Quellen verbunden ist."""
    if not _NAME.match(bereich):
        raise ValueError(f"ungültiger Arbeitsbereich {bereich!r}")
    if not verlauf:
        raise ValueError("leeres Gespräch")
    jetzt = datetime.now()
    titel = re.sub(r"[\\/:*?\"<>|#^\[\]]", " ", titel or verlauf[0][0]).strip()[:60] or "Gespräch"
    ordner = config.DATEN / GESPRAECHE / bereich
    ordner.mkdir(parents=True, exist_ok=True)
    ziel = ordner / f"{jetzt:%Y-%m-%d %H%M} {titel}.md"
    zeilen = ["---", "type: gespraech", f"bereich: {bereich}", f"datum: {jetzt:%Y-%m-%d %H:%M}",
              f"para: {para(bereich)}", "---", "", f"# {titel}", "",
              f"Arbeitsbereich: [[{bereich}/index|{bereich}]]", ""]
    quellen: list[str] = []
    for frage, antwort, *rest in verlauf:
        zeilen += [f"## {frage.strip()}", "", antwort.strip(), ""]
        for k in (rest[0] if rest else []):
            if k not in quellen:
                quellen.append(k)
    if quellen:
        zeilen += ["## Verweise", ""] + [f"- {_verweis(bereich, k)}" for k in quellen] + [""]
    ziel.write_text("\n".join(zeilen), encoding="utf-8")
    aktualisieren()
    return ziel
