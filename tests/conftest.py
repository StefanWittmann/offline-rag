"""Shared pytest fixtures.

Hermetic config reloads. Tests that exercise env-gated config
(test_research_config, test_document_chat_websearch) call
``importlib.reload(offline_rag.config)``, which re-runs ``load_dotenv()`` at the module
top and re-reads the developer's local ``agent/.env``. That silently overrides a
test's monkeypatched environment — e.g. a ``delenv``'d ``SEARXNG_URL`` /
``CRAWL4AI_URL`` gets repopulated from the file — so "research disabled when
unset" assertions fail on any machine whose ``.env`` has those URLs set (exactly
the local-dev setup once websearch is enabled).

The autouse fixture below stubs ``dotenv.load_dotenv`` to a no-op for the
duration of each test, so a config reload reads only what the test put in
``os.environ`` via monkeypatch, never the on-disk ``.env``. The real ``.env`` is
still loaded once at collection time (the first import of ``app.config`` runs
before any fixture), so ``os.environ`` keeps its real values for the live tests.
"""

import pytest


@pytest.fixture(autouse=True)
def _hermetic_dotenv(monkeypatch):
    """Make ``importlib.reload(offline_rag.config)`` ignore the on-disk .env (see module docstring)."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)


@pytest.fixture(autouse=True)
def _disable_auto_orient(monkeypatch):
    """Keep the photo orientation probe (orient.upright → a live VLM call) OUT of unit tests by
    default: photos.assemble_pdf auto-orients in prod, but on a dev box the oMLX server is reachable
    at localhost:11434, so the real probe would fire and non-deterministically rotate blank fixtures.
    Tests that exercise orientation opt back in explicitly (setenv OKF_AUTO_ORIENT=1) or monkeypatch
    orient.upright directly."""
    monkeypatch.setenv("OKF_AUTO_ORIENT", "0")
