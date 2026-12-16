"""Kommandozeile: `uv run offline-rag <befehl>`.

    pruefen                          Modellserver erreichbar? Modell geladen?
    einlesen <bereich> <pdf> [...]   PDFs in einen Arbeitsbereich einlesen
    fragen <bereich> ["Frage"]       eine Frage stellen, ohne Frage: Gespräch im Terminal
                                     --speichern: als Notiz nach Gespräche/<bereich>/
    liste                            Arbeitsbereiche nach PARA, mit Dokumenten
    para <bereich> <kategorie>       einordnen: projekte, bereiche, ressourcen, archiv
    vault                            Start.md und Obsidian-Einstellungen neu schreiben
    entfernen <bereich> <dokument>   ein Dokument aus einem Bereich löschen
    web [--port 8765]                lokale Chat-Seite im Browser
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import urllib.request
from pathlib import Path

from offline_rag import config


def _pruefen() -> int:
    url = config.OMLX_BASE_URL.rstrip("/") + "/models"
    req = urllib.request.Request(url)
    if config.OMLX_API_KEY:
        req.add_header("Authorization", f"Bearer {config.OMLX_API_KEY}")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            ids = [m.get("id") for m in json.load(r).get("data", [])]
    except Exception as exc:  # noqa: BLE001
        print(f"❌ Modellserver unter {config.OMLX_BASE_URL} nicht erreichbar: {exc}")
        print("   Splash starten (scripts/splash-starten.sh) oder oMLX, siehe README.")
        return 1
    print(f"✅ Modellserver {config.OMLX_BASE_URL}: {len(ids)} Modell(e)")
    fehlt = 0
    for rolle, name in (("Chat", config.CHAT_MODEL),
                        ("Tabellen", config.OKF_VISION_MODEL or config.OMLX_MODEL),
                        ("Abbildungen", config.OKF_VISION_DESC_MODEL or config.OMLX_MODEL)):
        ok = name in ids
        fehlt += not ok
        print(f"{'✅' if ok else '❌'} {rolle}: {name}")
    if fehlt:
        print("   Angebotene Modelle: " + ", ".join(i for i in ids if i))
    print(f"   Daten: {config.DATEN}")
    return 1 if fehlt else 0


def _einlesen(bereich: str, pdfs: list[str]) -> int:
    from offline_rag import arbeitsbereich as ab
    dateien = []
    for p in pdfs:
        path = Path(p).expanduser()
        if not path.is_file():
            print(f"❌ Datei fehlt: {path}")
            return 1
        dateien.append((path.name, path.read_bytes()))
    erg = ab.einlesen(bereich, dateien, fortschritt=lambda t: print(f"  {t}", flush=True))
    for f in erg["fehler"]:
        print(f"❌ {f}")
    print(f"✅ {bereich}: {len(erg['gebaut'])} eingelesen, {len(erg['uebersprungen'])} unverändert, "
          f"{erg['konzepte']} Konzepte, {erg['abbildungen']} Abbildungen")
    return 1 if erg["fehler"] else 0


def _statistik_zeile(s: dict, rueckfall: bool) -> str:
    teile = []
    if s.get("ttft_s") is not None:
        teile.append(f"TTFT {s['ttft_s']:.1f} s")
    if s.get("tok_s") is not None:
        teile.append(f"{s['tok_s']:.1f} tok/s")
    if s.get("token"):
        teile.append(f"{s['token']} Token")
    if s.get("kontext"):
        teile.append(f"{s['kontext']} Kontext")
    if s.get("gesamt_s") is not None:
        teile.append(f"{s['gesamt_s']:.1f} s")
    if (s.get("anfragen") or 0) > 1:
        teile.append(f"{s['anfragen']} Anfragen")
    if rueckfall:
        teile.append("Stichwortsuche")
    return " · ".join(teile)


def _frage_live(bereich: str, frage: str, verlauf=None, denken="aus"):
    """Stellt die Frage und schreibt die Antwort mit, während sie entsteht; danach die Quellen
    und die Kennzahlen. Beginnt die Antwort neu (Nachfrage, Rückfall), steht das im Terminal."""
    gezeigt = [""]
    gedacht = [""]
    dim, aus = ("\033[2m", "\033[0m") if sys.stdout.isatty() else ("", "")

    def denk(text: str):
        if not gedacht[0]:
            print(f"{dim}Denken:{aus}")
        neu = text[len(gedacht[0]):] if text.startswith(gedacht[0]) else "\n[neu]\n" + text
        print(f"{dim}{neu}{aus}", end="", flush=True)
        gedacht[0] = text

    def mit(text: str):
        if gedacht[0] and not gezeigt[0] and text:
            print("\n")
        if text.startswith(gezeigt[0]):
            print(text[len(gezeigt[0]):], end="", flush=True)
        else:
            print("\n\n[neuer Versuch]\n" + text, end="", flush=True)
        gezeigt[0] = text

    antwort = asyncio.run(ab_fragen(bereich, frage, verlauf, bei_text=mit, denken=denken,
                                    bei_denken=denk))
    if gezeigt[0] and antwort.text.startswith(gezeigt[0]):
        print(antwort.text[len(gezeigt[0]):])
    else:
        print(("\n\n" if gezeigt[0] else "") + antwort.text)
    zeile = _statistik_zeile(antwort.statistik, antwort.rueckfall)
    if zeile:
        print(f"\n  {zeile}")
    return antwort


def ab_fragen(*a, **k):
    from offline_rag import arbeitsbereich as ab
    return ab.fragen(*a, **k)


def _fragen(bereich: str, frage: str | None, speichern: bool = False, denken="aus") -> int:
    from langchain_core.messages import AIMessage, HumanMessage

    from offline_rag import vault
    paare: list = []
    if frage:
        antwort = _frage_live(bereich, frage, denken=denken)
        paare.append((frage, antwort.text, antwort.konzepte))
        if speichern:
            print(f"\nGespeichert: {vault.gespraech_speichern(bereich, paare)}")
        return 0
    verlauf: list = []
    print(f"Gespräch mit „{bereich}“. Leere Zeile beendet.")
    while True:
        try:
            frage = input("\n› ").strip()
        except EOFError:
            break
        if not frage:
            break
        print()
        antwort = _frage_live(bereich, frage, verlauf, denken=denken)
        verlauf += [HumanMessage(content=frage), AIMessage(content=antwort.text)]
        paare.append((frage, antwort.text, antwort.konzepte))
    if speichern and paare:
        print(f"Gespeichert: {vault.gespraech_speichern(bereich, paare)}")
    return 0


def _liste() -> int:
    from offline_rag import arbeitsbereich as ab
    from offline_rag import vault
    bereiche = ab.liste()
    if not bereiche:
        print(f"Noch keine Arbeitsbereiche in {config.DATEN}.")
    for k, titel in vault.PARA.items():
        drin = [b for b in bereiche if b["para"] == k]
        if not drin:
            continue
        print(f"{titel}")
        for b in drin:
            print(f"  {b['name']}: {len(b['dokumente'])} Dokument(e), {b['konzepte']} Konzepte, "
                  f"{b['abbildungen']} Abbildungen")
            for d in b["dokumente"]:
                print(f"    - {d}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="offline-rag", description="Fragen an eigene Dokumente, lokal.")
    ap.add_argument("-v", "--ausfuehrlich", action="store_true", help="Protokoll ausgeben")
    sub = ap.add_subparsers(dest="befehl", required=True)
    sub.add_parser("pruefen", help="Modellserver und Modelle prüfen")
    p = sub.add_parser("einlesen", help="PDFs einlesen")
    p.add_argument("bereich")
    p.add_argument("pdf", nargs="+")
    p = sub.add_parser("fragen", help="Frage stellen")
    p.add_argument("bereich")
    p.add_argument("frage", nargs="?")
    p.add_argument("--speichern", action="store_true", help="Gespräch als Notiz speichern")
    p.add_argument("--denken", nargs="?", const="auto", default="aus", metavar="STUFE",
                   help="Modell denkt vor der Antwort (gedimmt angezeigt). Ohne STUFE: Standard "
                        "des Modells; sonst z. B. low, high, xhigh")
    sub.add_parser("liste", help="Arbeitsbereiche zeigen")
    p = sub.add_parser("para", help="Arbeitsbereich nach PARA einordnen")
    p.add_argument("bereich")
    p.add_argument("kategorie", choices=["projekte", "bereiche", "ressourcen", "archiv"])
    sub.add_parser("vault", help="Start.md und Obsidian-Einstellungen schreiben")
    p = sub.add_parser("entfernen", help="Dokument entfernen")
    p.add_argument("bereich")
    p.add_argument("dokument")
    p = sub.add_parser("web", help="lokale Chat-Seite")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.ausfuehrlich else logging.WARNING,
                        format="%(asctime)s %(name)s %(message)s")

    if a.befehl == "pruefen":
        return _pruefen()
    if a.befehl == "einlesen":
        return _einlesen(a.bereich, a.pdf)
    if a.befehl == "fragen":
        return _fragen(a.bereich, a.frage, a.speichern, a.denken)
    if a.befehl == "liste":
        return _liste()
    if a.befehl == "para":
        from offline_rag import vault
        vault.para_setzen(a.bereich, a.kategorie)
        print(f"{a.bereich} → {vault.PARA[a.kategorie]}")
        return 0
    if a.befehl == "vault":
        from offline_rag import vault
        print(f"Vault: {config.DATEN} (in Obsidian als Vault öffnen), Übersicht: {vault.aktualisieren()}")
        return 0
    if a.befehl == "entfernen":
        from offline_rag import arbeitsbereich as ab
        ab.entfernen(a.bereich, a.dokument)
        return 0
    if a.befehl == "web":
        import uvicorn
        print(f"Chat-Seite: http://{a.host}:{a.port}")
        uvicorn.run("offline_rag.web:app", host=a.host, port=a.port, log_level="warning")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
