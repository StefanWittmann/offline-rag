# offline-rag

**Ask questions about your own PDFs — fully offline, on your Mac.**

No cloud, no API keys, no vector database. Your documents never leave the machine. A local
model reads tables and figures, answers stream in seconds, and every answer cites its sources
with page numbers. The data folder doubles as an [Obsidian](https://obsidian.md) vault.

![License: MIT](https://img.shields.io/badge/license-MIT-blue)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-M1%2B-black)
![Offline](https://img.shields.io/badge/network-not%20required-success)

![The chat page answering from a dimension drawing in a motorcycle manual, with sources, page numbers and live stats](docs/chat.png)

> The command line, the chat page and the answers are in German (`einlesen` = ingest,
> `fragen` = ask). Documents can be in any language the model reads.

---

## Why

Most RAG setups need an embedding model, a vector store, a chunking strategy and a cloud LLM.
offline-rag takes a deliberately simple route:

- **Documents become Markdown, not vectors.** Every PDF turns into a folder of small Markdown
  notes — sections, tables, figures — linked to each other, following Google's
  [Open Knowledge Format (OKF)](https://github.com/GoogleCloudPlatform/open-knowledge-format).
  You can read, grep and version them.
- **Retrieval is deterministic.** A keyword index finds the anchor notes, one hop along their
  links adds the context. No embeddings, no similarity thresholds to tune.
- **One model call per answer.** The model writes the answer once, from the retrieved notes.
  No agent loops, no tool-calling round trips — which is why answers are fast.
- **Everything is inspectable.** Which notes were used, what the model saw, why it answered
  that way: it is all plain files.

## How it works

```mermaid
flowchart LR
    PDF[PDF] --> X[Extract text<br/>pdfplumber · pypdfium2]
    X --> V[Read tables & figures<br/>with the vision model]
    V --> B[Markdown bundle<br/>sections · tables · figures<br/>+ search index]
    B --> Q{Question}
    Q --> A[Anchor notes<br/>via index]
    A --> H[+1 hop along<br/>note links]
    H --> M[One model call<br/>streamed answer]
    M --> S[Answer with sources<br/>and page numbers]
    M -. nothing found .-> K[Keyword fallback] --> M
```

**Ingest.** Text is extracted page by page. Pages that are scanned, or dominated by tables or
technical drawings, are rendered and read by the vision model, so values that live only in a
dimension drawing or a spec table become searchable text. The result is an OKF bundle: one
Markdown file per concept (`product/`, `sections/`, `figures/`, `tables/`), each with a YAML
header (`type`, `title`, `description`, …) and a `## Related` list of links to neighbouring
concepts, plus a retrieval index. One deliberate deviation from the spec: links are written as
Obsidian wikilinks (`[[document/path|Title]]`) instead of plain Markdown links, so the data
folder opens as an Obsidian vault with a working graph view.

**Answer.** The index picks the anchor notes for the question, their `## Related` links add
one hop of context, and the model writes a single answer. It starts with a one-line verdict
(`GEFUNDEN: ja/nein` — found yes/no). On "no", the draft is discarded *before* it is shown,
and a keyword search over all notes gets a second chance. The answer ends with the paths of the
notes it relied on; those become the source list with page numbers.

**Structured output without a grammar.** The answer is plain text plus three marker lines,
parsed and validated with [pydantic-ai](https://ai.pydantic.dev) (`TextOutput`, automatic retry
on a malformed reply). No JSON mode, no server-side grammar, no output token cap. This turned
out more robust than JSON: German quotes like „…" closed with a straight `"` break a JSON
string, and a grammar-constrained decoder then keeps emitting whitespace until the context ends.

## Features

- **Chat page** in the browser, same stack as the Splash chat page: one HTML file, vendored
  markdown-it and highlight.js, no build step, no CDN.
- **Streaming answers** with live stats under each reply: time to first token, tokens per
  second, answer and context tokens, total time.
- **Thinking switch** with the levels the model reports (for Qwen 4: Auto, Extra high, High,
  Low, Off). The reasoning streams into a collapsible box above the answer.
- **Workspaces**: group any number of PDFs; questions run across all documents of a workspace.
  Re-ingesting an unchanged PDF is skipped, a changed one is replaced.
- **Obsidian vault**: notes link with `[[document/path|Title]]`, the graph view is color-coded by
  note type, and saved conversations become notes that link to their sources.
- **PARA**: file workspaces as Projects, Areas, Resources or Archive (Tiago Forte); `Start.md`
  gives the overview.
- **Command line** for everything, including live streaming in the terminal.
- **Docker** image for the app (the model server stays on the Mac for GPU access).

## Performance

Measured on a Mac Studio **M1 Ultra, 64 GB**, with Qwen 4 35B-A3B (4-bit) on Splash, thinking off:

| | |
|---|---|
| First token | ~0.1 s with a warm cache, 2–3 s cold (retrieval included) |
| Generation speed | 80–150 tokens/s |
| Typical answer, end to end | 1–6 s |
| Ingest, 23-page manual | ~35 s |
| Ingest, 140-page manual | ~3 min |
| Ingest, 107-page scanned manual | ~4.5 min (every page goes through the vision model) |

Thinking costs time: the same question took 1.5 s with thinking off and 5–8 s with it on.

## Requirements

- Mac with Apple Silicon (M1 or newer), 32 GB RAM or more
- ~25 GB free disk space for the model
- a local OpenAI-compatible model server: **[Splash](https://github.com/incoai/splash)**
  (default) or **[oMLX](https://github.com/jundot/omlx)**
- [uv](https://docs.astral.sh/uv/) (the installer offers to set it up)

## Quick start

```bash
git clone https://github.com/StefanWittmann/offline-rag.git
cd offline-rag
scripts/installieren.sh          # checks the machine, installs deps, offers the model download
scripts/splash-starten.sh        # in a separate terminal: start the model server
uv run offline-rag pruefen       # is everything ready?
uv run offline-rag web           # → http://127.0.0.1:8765
```

The installer asks before every download. Setting up by hand:

1. **Install Splash.** M3 or newer: `brew install incoai/tap/splash`. M1/M2: the unofficial
   port `splash-m1` from https://github.com/paperniuk/splash.
2. **Set up the model folder:** `scripts/splash-modell-einrichten.sh` downloads
   `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, the tokenizer files from
   `mlx-community/Qwen4-35B-A3B-4bit` and the draft model `RadixArk/Qwen4-35B-A3B-Dflash2`
   into `~/offline-rag-modelle/qwen4-oq4e` (~21 GB).
3. **Start Splash with vision enabled:** `scripts/splash-starten.sh`. Tables and figures are read
   by the same model as images, so do not pass `--language-only`.
4. `uv sync`, `cp .env.beispiel .env`, `uv run offline-rag pruefen`.

**oMLX instead of Splash:** set `MODELL_URL=http://127.0.0.1:11434/v1` and
`MODELL=Qwen4-35B-A3B-oQ4e-mtp` in `.env`. Nothing else changes — the structured answers need no
server-specific feature.

## Usage

```bash
uv run offline-rag einlesen manuals ~/Downloads/owners-manual.pdf   # ingest into workspace "manuals"
uv run offline-rag fragen manuals "Welcher Reifendruck vorne?"      # ask, streamed
uv run offline-rag fragen manuals                                   # interactive chat in the terminal
uv run offline-rag fragen manuals --denken                          # with thinking (model's default level)
uv run offline-rag fragen manuals --denken low                      # pick a thinking level
uv run offline-rag fragen manuals --speichern                       # save the conversation as a note
uv run offline-rag para manuals ressourcen                          # projekte | bereiche | ressourcen | archiv
uv run offline-rag liste                                            # workspaces by PARA
uv run offline-rag entfernen manuals owners-manual                  # remove a document
uv run offline-rag web                                              # chat page on 127.0.0.1:8765
```

## Data folder and Obsidian

Everything lives in `~/offline-rag-daten` (override with `OFFLINE_RAG_DATEN`). Open it in
Obsidian with *Open folder as vault*.

```
Start.md                        overview by PARA (written by offline-rag)
<workspace>/index.md            documents of the workspace
<workspace>/<document>/         product/ sections/ figures/ tables/ images/ — linked notes
Gespräche/<workspace>/          saved conversations, linked to their sources
.obsidian/graph.json            graph colors per note type (only created if missing)
```

Saved conversations deliberately live outside the workspaces: retrieval reads every Markdown
file in a workspace, and saved answers would otherwise count as document content.
Files written by offline-rag are overwritten on the next ingest; keep your own notes in your
own folders.

## Configuration

`.env` (see `.env.beispiel`):

| Variable | Default | Meaning |
|---|---|---|
| `MODELL_URL` | `http://127.0.0.1:8000/v1` | OpenAI-compatible endpoint |
| `MODELL` | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` | model for answers and vision |
| `MODELL_KEY` | – | API key, only if your server requires one |
| `OKF_VISION_MODEL`, `OKF_VISION_DESC_MODEL` | `MODELL` | separate models for tables / figures |
| `OFFLINE_RAG_DATEN` | `~/offline-rag-daten` | data folder (= Obsidian vault) |
| `STRUKTUR_WIEDERHOLUNGEN` | `2` | retries on a malformed answer |

## Docker

```bash
scripts/splash-starten.sh --host 0.0.0.0 --allowed-host host.docker.internal   # on the Mac
docker compose up --build                                                       # → http://127.0.0.1:8765
```

Docker on macOS has no access to the Apple GPU, so the model server keeps running on the Mac and
the container reaches it via `host.docker.internal`. Splash listens on 127.0.0.1 by default,
hence the two flags. The data folder is mounted from `~/offline-rag-daten`
(`OFFLINE_RAG_DATEN_HOST=…` for another folder, `DOCKER_MODELL_URL=…` for another server).

## Project layout

```
offline_rag/
  cli.py             command line
  web.py             FastAPI app: chat page, streaming endpoint (NDJSON), ingest jobs
  seite.html         the chat page (a single file)
  arbeitsbereich.py  workspaces: ingest, ask, stats
  gebunden.py        structured answers via pydantic-ai (TextOutput, streaming, thinking)
  vault.py           Obsidian vault, PARA, saved conversations
  okf/               ingest and retrieval: extraction, vision, tables, bundles, index, answer
scripts/             installer, model setup, Splash start
tests/               340 tests — no model server, no document fixtures
```

## Development

```bash
uv sync
uv run pytest            # 340 tests, a few seconds, fully offline
```

## Limitations

- Retrieval is keyword-based. Questions whose answer is spread across many pages, or phrased
  very differently from the document, are the weakest spot; the keyword fallback helps but does
  not always find everything.
- Form fields drawn as single-digit boxes (dates, postcodes) are transcribed as loose digits and
  can be misread by the answer model.
- Ingesting large scanned documents is slow, because every figure page goes through the vision
  model.
- Developed and tested with Splash on an M1 Ultra. oMLX and other OpenAI-compatible servers use
  the same API and should work, but are less tested.

## License

[MIT](LICENSE). Third-party components and their licenses: [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
