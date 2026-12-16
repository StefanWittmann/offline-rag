"""Die neuen Teile von offline-rag: Arbeitsbereiche, Chat-Seite, Messung (ohne Modell)."""
import asyncio

import pytest
from fastapi.testclient import TestClient

from offline_rag import arbeitsbereich as ab
from offline_rag import config


@pytest.fixture
def daten(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATEN", tmp_path)
    return tmp_path


def test_name_wird_geprueft(daten):
    assert ab.pfad("handbuch-1") == daten / "handbuch-1"
    for falsch in ("../x", "Gross", "", "a/b", "-x"):
        with pytest.raises(ValueError):
            ab.pfad(falsch)


def test_dokument_name():
    assert ab.dokument_name("Online_Handbuch (2).PDF") == "online-handbuch-2"
    assert ab.dokument_name("!!!.pdf") == "dokument"


def test_leerer_bereich_antwortet_ohne_modell(daten):
    antwort = asyncio.run(ab.fragen("leer", "Wie lang?"))
    assert not antwort.gefunden and "PDF einlesen" in antwort.text


def test_web_seite_und_bilder(daten):
    c = TestClient(__import__("offline_rag.web", fromlist=["app"]).app)
    r = c.get("/")
    assert r.status_code == 200 and "statisch/markdown-it-15.0.2.min.js" in r.text
    assert c.get("/statisch/markdown-it-15.0.2.min.js").status_code == 200
    assert c.get("/statisch/highlight-11.12.0.min.js").status_code == 200
    assert c.get("/api/bereiche").json() == []
    (daten / "b" / "doc" / "images").mkdir(parents=True)
    (daten / "b" / "doc" / "images" / "p1.png").write_bytes(b"\x89PNG")
    (daten / "geheim.txt").write_text("x")
    assert c.get("/api/okf-images/b/doc/images/p1.png").status_code == 200
    assert c.get("/api/okf-images/b/..%2Fgeheim.txt").status_code == 404
    assert c.get("/api/okf-images/b/doc/fehlt.png").status_code == 404
    assert c.post("/api/bereiche/Falsch/fragen", json={"frage": "x"}).status_code == 400
    r = c.post("/api/bereiche/b/einlesen", files={"dateien": ("a.txt", b"x")})
    assert r.status_code == 400


def test_web_fragen_strom(daten, monkeypatch):
    import json as _json

    from offline_rag import arbeitsbereich as ab
    web = __import__("offline_rag.web", fromlist=["app"])
    ab.pfad("strom").mkdir(parents=True)

    async def fake(name, frage, verlauf, bei_text=None, denken=False, bei_denken=None):
        assert denken is True
        bei_denken("Ich überlege")
        bei_text("Hallo")
        bei_text("Hallo Welt")
        return ab.Antwort("Hallo Welt\n\n**Quellen**", True, ["x/y.md"], False)
    monkeypatch.setattr(ab, "fragen", fake)
    r = TestClient(web.app).post("/api/bereiche/strom/fragen/strom", json={"frage": "?", "verlauf": [], "denken": True})
    evs = [_json.loads(z) for z in r.text.splitlines() if z]
    assert [e["t"] for e in evs] == ["denken", "text", "text", "fertig"]
    assert evs[2]["text"] == "Hallo Welt" and evs[-1]["konzepte"] == ["x/y.md"]


def test_statistik_aus_laeufen():
    from offline_rag import arbeitsbereich as ab
    s = ab._statistik(0.0, [
        {"start": 1.0, "erstes": 1.5, "ende": 3.5, "ein_token": 4000, "aus_token": 100, "anfragen": 1},
        {"start": 4.0, "erstes": 4.2, "ende": 6.2, "ein_token": 3000, "aus_token": 200, "anfragen": 2}])
    assert s["ttft_s"] == 1.5 and s["token"] == 300 and s["kontext"] == 7000
    assert s["tok_s"] == 75.0 and s["anfragen"] == 3      # 300 Token in 2 s + 2 s Erzeugung
