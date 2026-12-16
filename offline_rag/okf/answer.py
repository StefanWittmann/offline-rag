"""Die strukturierte Antwort der OKF-Synthese und ihr Textformat.

Das Modell beginnt mit GEFUNDEN: ja/nein, schreibt dann die Antwort als normalen Text und hängt
KONZEPTE/ABBILDUNGEN an (ANTWORT_FORM).
`aus_text` zerlegt das in ein geprüftes OkfAnswer; bei Formfehlern wirft es ModelRetry, dann fragt
pydantic-ai mit dieser Begründung nach (offline_rag.gebunden).

Warum kein JSON: Im deutschen Antworttext schließt das Modell „Anführungszeichen" gern mit einem
geraden ", und das beendet in JSON den Text. Die Antwort war dann kaputt; unter einer
JSON-Grammatik schrieb das Modell danach Leerraum bis ans Ende des Kontexts.
"""
from __future__ import annotations

import re

from pydantic import BaseModel
from pydantic_ai import ModelRetry


class OkfAnswer(BaseModel):
    answer_found: bool = True
    answer: str
    cited_concepts: list[str] = []
    cited_figures: list[str] = []


ANTWORT_FORM = (
    "FORM DER ANTWORT: Die ERSTE Zeile lautet GEFUNDEN: ja oder GEFUNDEN: nein. Danach folgt der "
    "Antworttext (deutsche Prosa, Markdown erlaubt). Am Ende folgen zwei Zeilen, jede auf einer "
    "eigenen Zeile:\n"
    "KONZEPTE: Pfade durch Komma getrennt, oder leer\n"
    "ABBILDUNGEN: Pfade durch Komma getrennt, oder leer\n"
    "Kein JSON, kein Codeblock."
)

_ZEILE = re.compile(r"^[ \t>*_\-`]*(GEFUNDEN|KONZEPTE|ABBILDUNGEN)[ \t*_`]*:[ \t*_`]*(.*)$",
                    re.IGNORECASE | re.MULTILINE)
_JA = ("ja", "yes", "true", "wahr")
_NEIN = ("nein", "no", "false", "falsch")


_SCHLUESSEL = ("GEFUNDEN", "KONZEPTE", "ABBILDUNGEN")


def sichtbar(roh: str, nein_zeigen: bool = False) -> str:
    """Der Teil des gestreamten Rohtexts, der schon angezeigt werden darf.

    GEFUNDEN steht vorn: Solange die erste Zeile noch eine Angabezeile werden kann, wird nichts
    gezeigt; bei GEFUNDEN: nein gar nichts (dann folgt die Stichwortsuche und ihre Antwort, ohne
    dass vorher eine verworfene Antwort aufblitzt; `nein_zeigen` für die letzte Antwort, nach der
    nichts mehr kommt). Angezeigt wird der Text bis zur nächsten Angabezeile; eine angefangene
    letzte Zeile, die eine werden könnte (oder bisher nur Formatzeichen hat), wartet."""
    roh = roh or ""
    ganze, _, rest = roh.partition("\n")
    if not _:                                     # erste Zeile noch unvollständig
        kern = ganze.strip(" \t>*_-`").upper()
        if not kern or any(s.startswith(kern) or kern.startswith(s) for s in _SCHLUESSEL):
            return ""
    m = _ZEILE.match(roh)
    if m and m.group(1).upper() == "GEFUNDEN":
        if m.group(2).strip().lower().startswith(_NEIN) and not nein_zeigen:
            return ""
        roh = roh[m.end():].lstrip("\n")
    m = _ZEILE.search(roh)
    if m:
        return roh[:m.start()].rstrip()
    kopf, _, letzte = roh.rpartition("\n")
    kern = letzte.strip(" \t>*_-`").upper()
    if (letzte.strip() and not kern) or (kern and any(s.startswith(kern) or kern.startswith(s)
                                                      for s in _SCHLUESSEL)):
        return kopf.rstrip()
    return roh.rstrip()


def _pfade(wert: str) -> list[str]:
    out = []
    for teil in re.split(r"[,;\n]", wert):
        p = teil.strip().strip("-*`'\"[]()<> \t")
        if p and p.lower() not in ("leer", "keine", "keins", "none", "—", "-") and "/" in p:
            out.append(p)
    return out


def aus_text(text: str) -> OkfAnswer:
    """GEFUNDEN-Zeile, Antworttext, KONZEPTE/ABBILDUNGEN → OkfAnswer. Die Reihenfolge der Zeilen
    wird tolerant gelesen (GEFUNDEN darf auch am Ende stehen)."""
    text = (text or "").strip()
    treffer = list(_ZEILE.finditer(text))
    if not treffer:
        raise ModelRetry("Es fehlen die Angabezeilen. " + ANTWORT_FORM)
    werte: dict[str, str] = {}
    for i, m in enumerate(treffer):
        ende = treffer[i + 1].start() if i + 1 < len(treffer) else len(text)
        schluessel = m.group(1).upper()
        wert = m.group(2) if schluessel == "GEFUNDEN" else m.group(2) + "\n" + text[m.end():ende]
        werte.setdefault(schluessel, wert)
    # Antworttext: zwischen GEFUNDEN (falls vorn) und der ersten KONZEPTE/ABBILDUNGEN-Zeile
    vorn = treffer[0].group(1).upper() == "GEFUNDEN" and not text[:treffer[0].start()].strip()
    start = treffer[0].end() if vorn else 0
    stop = min([m.start() for m in treffer if m.start() >= start] or [len(text)])
    antwort = text[start:stop].strip()
    if not antwort:
        raise ModelRetry("Der Antworttext fehlt. " + ANTWORT_FORM)
    gefunden = werte.get("GEFUNDEN", "").strip().lower()
    if gefunden.startswith(_JA):
        found = True
    elif gefunden.startswith(_NEIN):
        found = False
    else:
        raise ModelRetry("Die Zeile GEFUNDEN muss ja oder nein enthalten. " + ANTWORT_FORM)
    return OkfAnswer(answer_found=found, answer=antwort,
                     cited_concepts=_pfade(werte.get("KONZEPTE", "")),
                     cited_figures=_pfade(werte.get("ABBILDUNGEN", "")))
