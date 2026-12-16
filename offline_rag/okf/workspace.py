"""Build PDFs into a multi-document OKF workspace (vision path) and chat across it.

Adapted from the okf-chat PoC's workspace.py — only the vision ingest + answer helpers are
kept; ingest is INCREMENTAL (one doc appended at a time) so a second upload grows the
workspace. The answer path is graph-native (in graph_answer.py): anchor via the retrieval
index → follow ## Related edges 1-hop → one structured synthesis via synthesize.
No ReAct gather agent; chat_node in okf_agent.py owns the orchestration."""
from __future__ import annotations

import hashlib
import json
import logging
import re as _re
import shutil as _shutil
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("offline_rag.okf")

from langchain_core.messages import HumanMessage

from offline_rag import gebunden
from offline_rag.okf import build_hybrid as bh
from offline_rag.okf import extract
from offline_rag.okf import links as okf_links
from offline_rag.okf import pages
from offline_rag.okf import manifest
from offline_rag.okf import retrieval_index as ri
from offline_rag.okf import tables as tbl
from offline_rag.okf import topic
from offline_rag.okf import vision as v
from offline_rag.okf.answer import ANTWORT_FORM, OkfAnswer, aus_text, sichtbar
from offline_rag.okf.okf import write_bundle

_RESERVED = {"index.md", "log.md"}

_IMG_LINK = _re.compile(r"!\[[^\]]*\]\(([^)]+)\)")

MAX_SOURCES = 8

# NB: figure IMAGES surface ONLY via the cited_figures clause below (the image_intent backstop was
# removed). If image questions stop showing figures, tune THIS clause. Guarded by prod-okf-image.spec.ts.
# The citation rules (cited_concepts / cited_figures / "Erfinde KEINE Pfade") are LOAD-BEARING — keep
# them verbatim. One addition layered on top: an ANCHOR to the current question (the synthesis saw the
# whole multi-turn history and would otherwise answer an earlier, previously-unanswered question when
# this turn's retrieval happened to surface its info — the context-bleed bug).
_SYNTH_CITATION_RULES = (
    "Schreibe die Antwort als klare deutsche Prosa. Trage in die Zeile KONZEPTE "
    "die Pfade der Konzept-Dateien ein, auf die du die Antwort stützt — exakt so geschrieben wie in "
    "den Tool-Ergebnissen. Trage in die Zeile ABBILDUNGEN die Pfade der Abbildungs-Konzepte (Pfade unter "
    "`figures/`, auf `.md` endend) ein, deren BILD gezeigt werden soll — nur wenn die Frage nach "
    "einem Bild/Aussehen verlangt oder eine Abbildung selbst die Antwort ist. Erfinde KEINE Pfade. "
    "Stütze JEDE konkrete Angabe — Namen, Zahlen, Ergebnisse, Zitate — AUSSCHLIESSLICH auf die "
    "Tool-Ergebnisse; wenn ein solches Detail dort nicht steht, erfinde es NICHT und ergänze es "
    "NICHT aus eigenem Wissen, sondern sage, dass es in den Dokumenten nicht genannt wird. Das gilt "
    "auch für ILLUSTRATIVE Beispiele: nenne keine Firmen-, Marken-, Produkt- oder Eigennamen als "
    "Beispiel («beispielsweise …», «wie etwa …»), wenn sie nicht wörtlich in den Tool-Ergebnissen stehen. "
    "Wenn die Quellen nichts hergeben, sage das knapp im Antworttext."
    " Behaupte NICHT, dass es ein Bild oder eine Abbildung zu der Frage gibt, wenn in den "
    "Tool-Ergebnissen KEIN Konzept unter `figures/` vorkommt — sage dann klar, dass es dazu "
    "keine Abbildung im Dokument gibt."
    " Schreibe GEFUNDEN: ja, wenn die oben stehenden Konzepte die Frage "
    "tatsächlich beantworten; schreibe GEFUNDEN: nein, wenn die Konzepte die Frage NICHT beantworten "
    "(dann genügt ein knapper Hinweis im Antworttext). "
)

# Model/type codes are OCR'd from scanned manuals: the SAME code appears with or without a slash
# and with the classic 1↔I / 0↔O confusions (e.g. the caption reads „FXSTD/1" while the user asks for
# „FXSTDI"). Retrieval already folds these (see retrieval_index._normalize_code), but the synthesis is
# a separate model read that would otherwise refuse to cite the figure („keine Abbildung die FXSTDI
# zeigt") — so it must treat such spellings as the same model when deciding cited_figures. Benign for
# docs without model codes.
_MODEL_CODE_HINT = (
    " Modell- oder Typencodes können mit oder ohne Schrägstrich und mit OCR-Verwechslungen "
    "geschrieben sein (eine «1» kann ein «I» sein, eine «0» ein «O»); «FXSTDI», «FXSTD/I» und "
    "«FXSTD/1» bezeichnen z. B. DASSELBE Modell. NUR wenn die Frage nach einem Bild/Foto/Aussehen "
    "verlangt und eine Abbildung denselben Modell-/Typencode trägt wie die Frage — auch bei solchen "
    "Schreibweisen —, trage sie in die Zeile ABBILDUNGEN ein. Bei einer reinen Sach-/Wertefrage (z. B. nach "
    "Maßen) trage KEINE Abbildung in die Zeile ABBILDUNGEN ein, nur weil der Modellcode übereinstimmt."
)


def _synth_instruction(question: str = "", docs: list[str] | None = None) -> str:
    """The trailing synthesis instruction. Anchors on the CURRENT question (so earlier turns don't
    bleed in) and grounds on the tool results. When `docs` (the names of the documents currently in
    the workspace) are passed, it states that a document IS present and forbids the false „keine
    Dokumente hochgeladen" claim the model would otherwise emit on thin retrieval (which made a
    loaded workspace look broken — as if ingest had failed / cards weren't saved)."""
    q = (question or "").strip()
    anchor = (
        f"Die AKTUELLE Frage des Nutzers lautet: «{q}». Beantworte AUSSCHLIESSLICH diese aktuelle "
        "Frage und KEINE früheren Fragen aus dem Gesprächsverlauf erneut, auch wenn die "
        "Tool-Ergebnisse jetzt Informationen dazu enthalten.\n\n"
    ) if q else ""
    ground = "auf Basis der oben stehenden Tool-Ergebnisse (glob/grep/read)"
    names = [str(d).strip() for d in (docs or []) if d and str(d).strip()]
    presence = ""
    if names:
        joined = ", ".join(f"«{n}»" for n in names)
        presence = (
            f" Im Workspace liegen bereits diese Dokumente vor: {joined}. Behaupte NIEMALS, dass "
            "kein Dokument vorliegt oder nichts hochgeladen wurde. Wenn die Tool-Ergebnisse zu "
            "dieser Frage nichts hergeben, sage knapp, dass du dazu im vorliegenden Dokument gerade "
            "nichts Passendes findest, und schlage eine konkretere Frage vor.")
    return (f"{anchor}Beantworte die Frage {ground}. {_SYNTH_CITATION_RULES}{_MODEL_CODE_HINT}{presence}"
            f"\n\n{ANTWORT_FORM}")


async def synthesize(answer_msgs: list, *, question: str = "",
                     docs: list[str] | None = None, bei_text=None,
                     statistik: dict | None = None, letzte: bool = False,
                     denken="aus", bei_denken=None) -> "OkfAnswer":
    """EINE strukturierte Synthese über die gesammelten Werkzeugergebnisse, über pydantic-ai
    (offline_rag.gebunden): das Modell schreibt Text plus drei feste Zeilen (answer.ANTWORT_FORM),
    answer.aus_text zerlegt und prüft das, bei Formfehlern fragt pydantic-ai nach. Kein JSON, keine
    Grammatik, keine Ausgabegrenze.

    `question` verankert die Synthese auf der aktuellen Frage (sonst beantwortet das Modell eine
    frühere, unbeantwortete Frage aus dem Verlauf). Jeder Fehler ergibt eine leere Antwort, für
    die der Aufrufer den Hinweis „keine saubere Antwort“ zeigt. `bei_text` (optional) bekommt beim
    Streamen den bisher sichtbaren Antworttext (ohne die Angabezeilen)."""
    msgs = [*answer_msgs, HumanMessage(content=_synth_instruction(question, docs))]
    try:
        # `letzte`: danach kommt kein Rückfall mehr, also auch eine „nein“-Antwort live zeigen
        weiter = (lambda roh: bei_text(sichtbar(roh, nein_zeigen=letzte))) if bei_text else None
        return await gebunden.strukturiert(msgs, aus_text, weiter, statistik,
                                           denken=denken, bei_denken=bei_denken)
    except Exception:  # noqa: BLE001 — Server weg oder nach allen Wiederholungen keine gültige Form
        log.warning("okf synthesize: strukturierte Antwort fehlgeschlagen", exc_info=True)
        return OkfAnswer(answer="")


def _strip_stray_prefix(answer: str) -> str:
    """Drop a leading stray reasoning token (thought/culle/wrap/…) — an artifact of some models the
    per-chunk filter misses when it arrives as a leading line OR glued to the first word
    of the answer ("wrap Das Motorrad …")."""
    from offline_rag.model import _STRAY_TOKENS
    lines = (answer or "").split("\n")
    while lines and (not lines[0].strip() or lines[0].strip().lower() in _STRAY_TOKENS):
        lines.pop(0)
    if lines:  # also strip a stray token glued to the FRONT of the first content line
        parts = lines[0].split(None, 1)
        if len(parts) == 2 and parts[0].lower() in _STRAY_TOKENS:
            lines[0] = parts[1]
    return "\n".join(lines)


def _served(thread_id: str, rel: str) -> str:
    return f"/api/okf-images/{thread_id}/{rel.lstrip('/')}"


def _concept_label(path: str) -> str:
    """A short human label for a cited concept path: '<kind> <name>'
    e.g. 'mydoc/figures/page-0007.md' -> 'figures page-0007'. The product overview (which has no
    single PDF page, so it falls back to this label) reads 'Übersicht' rather than the raw
    'product <doc>' stem."""
    p = Path(path)
    if p.parent.name == "product":
        return "Übersicht"
    return f"{p.parent.name} {p.stem}".strip()


def _page_for(root: Path, path: str, page_index: dict[str, int] | None = None) -> int | None:
    """The 1-based ORIGINAL-PDF page for a slug-prefixed concept path (e.g.
    'om-3402757/figures/page-0021-00.md'), read from the doc's `.okf-doc.json` retrieval index.
    Returns None when the doc, its index, the entry, or its page is missing (old bundles / page-less
    concepts) — the caller then falls back to the `_concept_label`.

    When `page_index` is provided (a dict built from `ri.load_workspace_index` — the same data,
    already loaded once per answer turn), it is consulted first and the disk read is skipped.
    Callers that pass None (the default) fall back to the original per-source disk-read path so
    all existing callers and tests continue to work unchanged."""
    path_clean = path.lstrip("/")
    if page_index is not None:
        return page_index.get(path_clean)
    # Disk-read fallback (used when no preloaded index is available).
    parts = path_clean.split("/", 1)
    if len(parts) != 2:
        return None
    slug, rel = parts
    meta_path = root / slug / DOC_META
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 — a missing/garbled index degrades to the label, never raises
        return None
    for e in meta.get("retrieval_index", []):
        if e.get("path") == rel and isinstance(e.get("page"), int):
            return e["page"] + 1
    return None


def _figure_image_md(root: Path, path: str, thread_id: str) -> str | None:
    """If `path` is a figure concept, return a served markdown image for its PNG, else None."""
    if "/figures/" not in path:
        return None
    p = root / path
    if not p.is_file():
        return None
    for m in _IMG_LINK.finditer(p.read_text(encoding="utf-8")):
        rel = m.group(1).strip().lstrip("/")
        return f"![{Path(rel).stem}]({_served(thread_id, rel)})"
    return None


def _image_figure_relpath(target: str) -> str | None:
    """Map an image link target — a served `/api/okf-images/<thread>/<slug>/images/<stem>.png` OR a
    bundle-relative `<slug>/images/<stem>.png` — to its figure concept relpath
    `<slug>/figures/<stem>.md`, so inline images can be gated on this turn's touched figures.
    Returns None for anything that isn't an okf bundle image (http, a non-image path, …)."""
    t = (target or "").strip()
    if t.startswith("http"):
        return None
    if t.startswith("/api/okf-images/"):
        rest = t[len("/api/okf-images/"):]
        parts = rest.split("/", 1)          # strip the <thread> segment
        rel = parts[1] if len(parts) == 2 else ""
    else:
        rel = t.lstrip("/")
    if "/images/" not in rel:
        return None
    slug_part, fname = rel.rsplit("/images/", 1)
    stem = fname.rsplit(".", 1)[0]
    if not slug_part or not stem:
        return None
    return f"{slug_part}/figures/{stem}.md"


def _rewrite_inline_images(text: str, thread_id: str, root: str | Path,
                           touched_set: set[str]) -> str:
    """Rewrite any bundle-relative markdown image link to the current thread's served URL. An image
    is rendered ONLY when its figure was CONSULTED THIS TURN (its `figures/<stem>.md` is in
    `touched_set`) — otherwise it is DROPPED. This blocks two failure modes: a hallucinated link
    (`![Motorrad](images/motorrad.png)`, no such figure) AND the context-bleed where the model copies
    a PRIOR answer's served image link out of the conversation history into this turn (a previous
    question's image would otherwise re-render). Bundle-relative links also require the file to exist."""
    root = Path(root)

    def _rw(m: _re.Match) -> str:
        target = m.group(1).strip()
        fig_rel = _image_figure_relpath(target)
        if fig_rel is None or fig_rel not in touched_set:   # not a this-turn figure → drop
            return ""
        if target.startswith("http") or target.startswith("/api/okf-images"):
            return m.group(0)
        rel = target.lstrip("/")
        if not (root / rel).is_file():        # hallucinated / non-existent → drop the image
            return ""
        return m.group(0).replace(target, _served(thread_id, rel))
    return _IMG_LINK.sub(_rw, text)


def _dedup_served_images(text: str) -> str:
    """Render each served figure image (`/api/okf-images/…`) AT MOST ONCE across the whole answer
    (body + Quellen). The model occasionally emits the same image link twice in the prose, or a
    figure shown inline is also rendered under Quellen when the per-source stem guard misses — keep
    the FIRST occurrence of each served URL and drop later duplicate embeds. Non-served links are
    left untouched (only `/api/okf-images/` embeds are de-duplicated)."""
    seen: set[str] = set()

    def _rw(m: _re.Match) -> str:
        url = m.group(1).strip()
        if "/api/okf-images/" not in url:
            return m.group(0)
        if url in seen:
            return ""
        seen.add(url)
        return m.group(0)
    return _IMG_LINK.sub(_rw, text)


def _inline_image_stems(body: str, root: Path, touched_set: set[str]) -> set[str]:
    """Stems of inline image links in `body` that WILL actually render — i.e. whose figure was
    consulted this turn (`touched_set`) and whose target file exists. Matches the gate in
    _rewrite_inline_images so a dropped (untouched/hallucinated) inline image does NOT count as a
    shown figure (which would wrongly suppress its Quellen image). Targets may be bundle-relative
    `<slug>/images/<stem>.png` or already-served URLs."""
    stems: set[str] = set()
    for m in _IMG_LINK.finditer(body):
        target = m.group(1).strip()
        fig_rel = _image_figure_relpath(target)
        if fig_rel is None or fig_rel not in touched_set:
            continue
        rel = target.lstrip("/")
        if target.startswith("/api/okf-images") or (root / rel).is_file():
            stems.add(Path(rel).stem)
    return stems


def _figure_is_table(root: Path, rel: str) -> bool:
    """True if a figure concept's body is a markdown grid (a spec/dims table rendered as a figure) —
    such a figure is a values source, not a 'look at this' picture, so it is not auto-surfaced."""
    p = root / rel
    return p.is_file() and "| ---" in p.read_text(encoding="utf-8")


def _doc_title(root: Path, slug: str) -> str:
    """The doc's display title (meta['title']) when present, else the slug.
    Image-only docs have their topic title written to meta by build_doc_into_workspace (Task 2)."""
    meta = doc_meta(root, slug)
    if meta and meta.get("title"):
        return meta["title"]
    return slug


def build_answer_with_sources(data: "OkfAnswer", thread_id: str, root: str | Path,
                              touched: list[str],
                              page_index: dict[str, int] | None = None) -> str:
    """Render an OkfAnswer (clean prose + cited_concepts/cited_figures) into the final answer
    with one compact **Quellen** [N] list. The model's cited_* are validated against the
    concepts actually consulted this turn (`touched` = ground truth, from concepts_touched):
    hallucinated paths are dropped; an empty/all-dropped cited set falls back to the full
    consulted set so prose answers still list their sources. Figure IMAGES render ONLY for
    validated cited_figures (and any real inline image the answer itself contains) — never for
    the broad touched fallback (the v0.74 thumbnail-gallery guard).

    `page_index` is an optional pre-built ``{slug-prefixed path: 1-based PDF page}`` map
    (constructed once per `chat_node` turn from `ri.load_workspace_index`); when provided,
    `_page_for` skips its per-source disk-read. Callers that omit it get the original behaviour."""
    root = Path(root)
    body = _strip_stray_prefix(data.answer or "")

    touched_set = set(touched)
    cited: list[str] = []
    seen: set[str] = set()
    for p in list(data.cited_concepts) + list(data.cited_figures):
        rel = (p or "").lstrip("/")
        if rel in touched_set and rel not in seen:
            seen.add(rel)
            cited.append(rel)
    chosen = cited if cited else list(touched)
    extra = max(0, len(chosen) - MAX_SOURCES)
    sources = chosen[:MAX_SOURCES]

    # Figures whose image to render: validated cited_figures ONLY (a figure cited merely as a
    # text source in cited_concepts is LISTED but NOT imaged — the deliberate-image guard, v0.74).
    render_figs = {p.lstrip("/") for p in data.cited_figures
                   if p.lstrip("/") in touched_set and "/figures/" in p}
    # Gap-A: when the answer is GROUNDED in a figure (a how-to / „wie sieht … aus" turn cites the
    # figure as a SOURCE in cited_concepts) but the model did not flag it for display, surface the
    # PRIMARY figure source — capped to ONE so the v0.74 thumbnail-gallery guard still holds, and
    # table-bodied figures (e.g. a spec/dims table) are excluded so a values answer stays text-only.
    if not render_figs:
        for p in data.cited_concepts:               # the model's ACTUAL citations, NOT the
            rel = (p or "").lstrip("/")              # touched fallback (which would re-dump figures)
            if rel in touched_set and "/figures/" in rel and not _figure_is_table(root, rel):
                render_figs = {rel}
                break

    inline_stems = _inline_image_stems(body, root, touched_set)   # this-turn inline figures shown
    body = _rewrite_inline_images(body, thread_id, root, touched_set)
    if not sources:
        return _dedup_served_images(body)

    lines = ["", "", "**Quellen**", ""]
    key_num: dict[str, int] = {}
    for path in sources:
        slug = path.split("/", 1)[0]
        page = _page_for(root, path, page_index)
        # Dedupe by what the user actually navigates to: one line per (doc, PDF page). Several
        # concepts on the same page collapse to a single „· Seite N"; page-less concepts stay
        # distinct by path. The figure image still attaches below (even on a deduped page).
        key = f"{slug}|{page}" if page is not None else f"#{path}"
        if key not in key_num:
            key_num[key] = len(key_num) + 1
            display = _doc_title(root, slug)
            label = f"{display} · Seite {page}" if page is not None else f"{display} — {_concept_label(path)}"
            lines.append(f"{key_num[key]}. {label}")
        if path in render_figs and Path(path).stem not in inline_stems:
            img = _figure_image_md(root, path, thread_id)
            if img:
                lines.append(f"   {img}")
    if extra:
        lines.append(f"… und {extra} weitere Konzepte durchsucht.")
    return _dedup_served_images(body + "\n".join(lines))


DOC_META = ".okf-doc.json"


def build_doc_into_workspace(name: str, pdf_bytes: bytes, root: str | Path,
                             word_limit: int = 120, *, progress=None) -> dict:
    """Build ONE PDF into root/<name>/ via the vision path. Writes NEUTRAL
    (bundle-relative) image links and a <name>/.okf-doc.json sidecar. Returns
    {records, figures, source_sha256}. Blocking — call inside asyncio.to_thread.

    `progress` (optional) is a sync callback `progress(phase, *, k=None, n=None)` reporting the
    pipeline phase ("text" → "figures" → "tables"); figures/tables also stream per-item (k, n).
    It feeds the live build card; never let it fail the build."""
    def _p(phase, *, k=None, n=None) -> None:
        if progress is None:
            return
        try:
            progress(phase, k=k, n=n)
        except Exception:  # noqa: BLE001 — progress is best-effort; never fail the build
            pass

    root = Path(root)
    doc_dir = root / name
    doc_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = doc_dir / "source.pdf"
    pdf_path.write_bytes(pdf_bytes)
    source_sha256 = hashlib.sha256(pdf_bytes).hexdigest()

    _p("text")
    page_texts = extract.extract_page_texts(str(pdf_path))
    joined = "\n\n".join(page_texts)
    text_concepts = bh.build(joined, product=name)
    try:
        pages.tag_concept_pages(text_concepts, page_texts, joined)   # section/record → extra["page"]
    except Exception:  # noqa: BLE001 — page-tagging is best-effort; never fail the build on it
        log.warning("okf pages: tag_concept_pages failed for %s", name, exc_info=True)
    # NEUTRAL image prefix: bundle-relative <name>/images, no thread_id / no /api.
    _p("figures")
    # Signature gate: cheap pre-check (pdfplumber page scan) before the expensive VLM pass.
    # v.figure_concepts internally also calls figure_page_indices — the double call is
    # acceptable; it saves all VLM passes on pure-text docs (e.g. uniserv).
    # resolve_figure_thresholds reads OKF_FIG_* env once so the gate and figure_concepts
    # use IDENTICAL thresholds — prevents a loosened env from silently zero-figure-ingesting
    # docs whose pages qualify under the new threshold but not the old hardcoded 0.10.
    rc, vo, wl = extract.resolve_figure_thresholds(word_limit)
    fig_pages_to_scan = extract.figure_page_indices(str(pdf_path), page_texts,
                                                    raster_cov=rc, vector_objs=vo, word_limit=wl)
    if fig_pages_to_scan:
        figs = v.figure_concepts(str(pdf_path), page_texts, image_dir=doc_dir / "images",
                                 image_url_prefix=f"{name}/images", word_limit=wl,
                                 on_progress=lambda k, n: _p("figures", k=k, n=n))
    else:
        figs = []   # signature gate: no figure-worthy pages → skip the VLM pass entirely
    _p("tables")
    # The table pass runs on ALL pdfplumber-detected tables — deliberately NOT excluding pages
    # the figure pass claimed. figure_concepts is TIME-BUDGETED (OKF_FIG_TIME_BUDGET_S, best
    # effort), so which pages end up as figure concepts varies run to run; excluding them here
    # made the deterministic table concepts (and their unpivot) appear/disappear with figure
    # timing (the eval flapped 27-30/30 on the Harley Modellabmessungen). A page carrying both a
    # figure and a table concept is harmless duplication; max_vlm caps the extra cost.
    try:
        tbls = tbl.table_concepts(str(pdf_path),
                                  on_progress=lambda k, n: _p("tables", k=k, n=n))
    except Exception:  # noqa: BLE001 — table pass is best-effort; never fail ingest on it
        log.warning("okf table: table_concepts failed for %s", str(pdf_path), exc_info=True)
        tbls = []
    # Image-only docs (photos/scans, no text layer): derive a topic from the VLM transcriptions and
    # enrich the always-present product concept so identity ("Um was geht es?") is answerable.
    topic_title = topic_summary = None
    try:
        if figs and extract.is_image_only_pdf(str(pdf_path), page_texts):
            t = topic.derive_topic([c.body for c in figs])
            if t:
                topic_title, topic_summary = t["title"], t.get("summary", "")
                for c in text_concepts:
                    if c.type == "product":
                        c.title = topic_title
                        c.description = (topic_summary or topic_title)[:160]
                        c.body = f"# {topic_title}\n\n{topic_summary}".strip()
    except Exception:  # noqa: BLE001 — topic is best-effort; never fail the build
        log.warning("okf topic: enrichment failed for %s", name, exc_info=True)
    all_concepts = text_concepts + figs + tbls
    okf_links.add_cross_links(all_concepts)     # OKF §5 cross-links (mutates .links); before write
    write_bundle(all_concepts, doc_dir, title=name,
                 description=f"{name} (vision-enriched)", method="hybrid+vision")
    records = len([c for c in text_concepts if c.type != "product"])
    figures = len(figs)
    built_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    # Deterministic retrieval index (no LLM) — powers find_relevant_concepts. Best-effort.
    index: list[dict] = []
    try:
        index = ri.build(all_concepts, page_texts=page_texts)
    except Exception:  # noqa: BLE001 — index is best-effort; never fail the build on it
        log.warning("okf retrieval_index: build failed for %s", name, exc_info=True)
    meta = manifest.doc_entry(name, source_sha256, built_at, "hybrid+vision",
                              count_concepts(doc_dir), figures)
    if topic_title:
        meta["title"] = topic_title
        meta["topic_summary"] = topic_summary or ""
    meta["retrieval_index"] = index
    (doc_dir / DOC_META).write_text(json.dumps(meta), encoding="utf-8")
    return {"records": records, "figures": figures, "source_sha256": source_sha256}


def _doc_dirs(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir()
                  if p.is_dir() and (p / "index.md").exists())


def collect_doc_meta(root: str | Path) -> list[dict]:
    """The per-doc metadata sidecars across the workspace (for the manifest).
    Discovery is by presence of .okf-doc.json (not index.md) so hand-assembled
    bundles and the test harness are covered."""
    out: list[dict] = []
    for d in sorted(Path(root).iterdir()):
        if d.is_dir():
            meta = doc_meta(root, d.name)
            if meta:
                out.append(meta)
    return out


def doc_meta(root: str | Path, slug: str) -> dict | None:
    p = Path(root) / slug / DOC_META
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None


def ingest_greeting(docs_meta: list[dict], concept_count: int, figure_count: int) -> str:
    """The post-ingest summary message text. Single doc → „<name>" wurde eingelesen … + counts;
    multi-doc → a combined opener + one line per doc. Deterministic (no LLM)."""
    counts = f"{concept_count} Konzepte · {figure_count} Abbildungen"
    docs = list(docs_meta or [])
    if not docs:
        return f"✅ Workspace bereit — {counts}."
    if len(docs) == 1:
        name = (docs[0].get("slug") or "Dokument").strip()
        return (f'„{name}" wurde eingelesen und kann jetzt befragt werden — {counts}.')
    lines = [f"📄 {len(docs)} Dokumente eingelesen und bereit ({counts}):"]
    for d in docs:
        lines.append(f'- „{(d.get("slug") or "Dokument").strip()}"')
    lines.append("\nFrag einfach drauflos.")
    return "\n".join(lines)


def remove_doc(root: str | Path, slug: str) -> None:
    _shutil.rmtree(Path(root) / slug, ignore_errors=True)


def version_decision(root: str | Path, slug: str, source_sha256: str) -> str:
    """add (new slug) | skip (same slug+hash) | replace (same slug, different hash)."""
    meta = doc_meta(root, slug)
    if meta is None:
        return "add"
    return "skip" if meta.get("source_sha256") == source_sha256 else "replace"


def rewrite_index(root: str | Path) -> None:
    """Rebuild the workspace index.md from whatever document bundles exist on disk."""
    root = Path(root)
    docs = _doc_dirs(root)
    lines = ["# Workspace", "", f"{len(docs)} documents:", ""]
    for d in docs:
        records = [p for p in (d).rglob("*.md")
                   if p.name not in _RESERVED and p.parent.name != "product"]
        lines.append(f"- [[{d.name}/index|{d.name}]] — {len(records)} concepts")
    root.mkdir(parents=True, exist_ok=True)
    (root / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def count_concepts(root: str | Path) -> int:
    """Total concept files in the workspace (excludes the reserved index.md/log.md)."""
    root = Path(root)
    return sum(1 for p in root.rglob("*.md") if p.name not in _RESERVED)


def count_figures(root: str | Path) -> int:
    """Figure concepts across the workspace — .md files under any `figures/` dir, excluding
    the reserved index.md/log.md that write_bundle creates per subdirectory."""
    root = Path(root)
    return sum(1 for p in root.rglob("*.md")
               if p.parent.name == "figures" and p.name not in _RESERVED)


def concepts_touched(messages: list) -> list[str]:
    """Ordered, deduped concept relpaths the agent surfaced content from this turn:
    read_concept path args + relpaths parsed from grep_concepts results, excluding the
    reserved index.md/log.md. First-appearance order. Shared by retrieval_stats and the
    answer source list so the stat and the Quellen list stay consistent."""
    out: list[str] = []
    seen: set[str] = set()

    def _push(rel: str) -> None:
        rel = rel.lstrip("/")
        if Path(rel).name in _RESERVED or rel in seen:
            return
        seen.add(rel)
        out.append(rel)

    # Build a map from tool_call_id to tool result message
    tool_results = {}
    for m in messages:
        if hasattr(m, "name") and hasattr(m, "tool_call_id"):
            tool_results[m.tool_call_id] = m

    # Process all AIMessages and their tool calls in order
    for m in messages:
        if not hasattr(m, "tool_calls") or not m.tool_calls:
            continue
        for tc in m.tool_calls:
            tool_id = tc.get("id")
            if tc.get("name") == "read_concept":
                p = (tc.get("args") or {}).get("path")
                if p:
                    _push(p)
            elif tc.get("name") == "grep_concepts":
                result_msg = tool_results.get(tool_id)
                if result_msg and getattr(result_msg, "name", None) == "grep_concepts":
                    content = result_msg.content if isinstance(result_msg.content, str) else ""
                    for line in content.splitlines()[1:]:  # skip the "N matches" header
                        rel = line.split(":", 1)[0].strip()
                        if rel.endswith(".md"):
                            _push(rel)
            elif tc.get("name") == "find_relevant_concepts":
                result_msg = tool_results.get(tool_id)
                if result_msg and getattr(result_msg, "name", None) == "find_relevant_concepts":
                    content = result_msg.content if isinstance(result_msg.content, str) else ""
                    for line in content.splitlines():
                        if line[:1].isspace():        # indented = body snippet, not a path
                            continue
                        token = line.split(" ", 1)[0].strip()
                        if token.endswith(".md"):
                            _push(token)

    return out


def retrieval_stats(messages: list, total_concepts: int) -> dict:
    """Retrieval-efficiency for one answered turn: how many DISTINCT concepts the agent
    surfaced content from (grep matches ∪ reads, via concepts_touched), the total tool
    calls, and the % of the corpus that footprint represents."""
    pulled = len(concepts_touched(messages))
    tool_calls = sum(len(getattr(m, "tool_calls", None) or []) for m in messages)
    pct = round(100 * pulled / total_concepts, 2) if total_concepts else 0.0
    return {"pulled": pulled, "total": total_concepts, "pct": pct, "tool_calls": tool_calls}
