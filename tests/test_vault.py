"""Obsidian-Verweise, PARA und gespeicherte Gespräche (ohne Modell)."""
import json

import pytest
from fastapi.testclient import TestClient

from offline_rag import config, vault
from offline_rag.okf.okf import Concept, Link, link_targets, load_bundle, wikilink, write_bundle


@pytest.fixture
def daten(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATEN", tmp_path)
    return tmp_path


def test_wikilink_und_ruecklesen():
    assert "[" not in wikilink("doc", "/sections/a.md", "Maße [mm]")[2:-2]
    w = wikilink("doc", "/sections/a.md", "Maße")
    assert w == "[[doc/sections/a|Maße]]"
    assert wikilink(None, "/sections/a.md", "T") == "[T](/sections/a.md)"
    text = "- siehe: [[doc/sections/a|A]]\n- [B](/figures/b.md)\n- [[doc/tables/c]]"
    assert link_targets(text) == ["/sections/a.md", "/figures/b.md", "/tables/c.md"]


def test_bundle_schreibt_obsidian_verweise(tmp_path):
    a = Concept(type="section", path="sections/a.md", title="A", body="Text A",
                links=[Link("verweist auf", "B", "/sections/b.md")])
    b = Concept(type="section", path="sections/b.md", title="B", body="Text B")
    root = write_bundle([a, b], tmp_path / "handbuch", title="H", description="d", method="m")
    roh = (root / "sections" / "a.md").read_text()
    assert "[[handbuch/sections/b|B]]" in roh and "](/" not in roh
    assert "[[handbuch/sections/a|A]]" in (root / "sections" / "index.md").read_text()
    geladen = {c.path: c for c in load_bundle(root)}
    assert geladen["sections/a.md"].links == ["/sections/b.md"]
    assert geladen["sections/a.md"].body == "Text A"


def test_alte_bundles_bleiben_lesbar(tmp_path):
    d = tmp_path / "alt" / "sections"
    d.mkdir(parents=True)
    (d / "a.md").write_text("---\ntype: section\n---\n\nText\n\n## Related\n- [B](/sections/b.md)\n")
    assert load_bundle(tmp_path / "alt")[0].links == ["/sections/b.md"]


def test_para_und_start(daten):
    (daten / "motorrad" / "doc").mkdir(parents=True)
    (daten / "motorrad" / "doc" / "index.md").write_text("# doc")
    (daten / "steuern").mkdir()
    assert vault.para("motorrad") == "ressourcen"
    vault.para_setzen("steuern", "projekte")
    assert vault.para("steuern") == "projekte"
    start = (daten / "Start.md").read_text()
    assert start.index("## Projekte") < start.index("[[steuern/index|steuern]]") < start.index("## Bereiche")
    assert "[[motorrad/doc/index|doc]]" in start
    graph = json.loads((daten / ".obsidian" / "graph.json").read_text())
    assert any(g["query"] == "path:figures" for g in graph["colorGroups"])
    with pytest.raises(ValueError):
        vault.para_setzen("steuern", "irgendwas")
    with pytest.raises(ValueError):
        vault.para_setzen("gibtsnicht", "archiv")


def test_gespraech_liegt_ausserhalb_des_arbeitsbereichs(daten):
    (daten / "motorrad").mkdir()
    ziel = vault.gespraech_speichern("motorrad", [("Wie lang?", "2423 mm", ["doc/sections/masse.md"])])
    assert ziel.parent == daten / vault.GESPRAECHE / "motorrad"
    text = ziel.read_text()
    assert "## Wie lang?" in text and "[[motorrad/doc/sections/masse|masse]]" in text
    assert not list((daten / "motorrad").rglob("*.md"))      # die Suche sieht das Gespräch nicht
    assert "Gespräch: [[Gespräche/motorrad/" in (daten / "Start.md").read_text()


def test_web_para_und_gespraech(daten):
    from offline_rag.web import app
    c = TestClient(app)
    (daten / "motorrad").mkdir()
    assert c.put("/api/bereiche/motorrad/para", json={"para": "bereiche"}).status_code == 200
    assert c.get("/api/bereiche").json()[0]["para"] == "bereiche"
    assert c.put("/api/bereiche/motorrad/para", json={"para": "x"}).status_code == 400
    r = c.post("/api/bereiche/motorrad/gespraeche", json={"titel": "Test", "verlauf": [
        {"rolle": "du", "text": "Frage?"}, {"rolle": "rag", "text": "Antwort.", "konzepte": []}]})
    assert r.status_code == 200 and r.json()["datei"].startswith("Gespräche/motorrad/")
    assert c.post("/api/bereiche/motorrad/gespraeche", json={"verlauf": []}).status_code == 400
