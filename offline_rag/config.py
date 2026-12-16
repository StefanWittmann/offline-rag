"""Einstellungen aus der Umgebung (oder aus `.env` im Arbeitsordner).

Alles läuft gegen einen lokalen, OpenAI-kompatiblen Modellserver: Splash (Standard) oder oMLX.
Siehe `.env.beispiel` und README.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Modellserver. Standard: Splash auf Port 8000. oMLX: http://127.0.0.1:11434/v1, Modell
# Qwen4-35B-A3B-oQ4e-mtp. Die alten Namen OMLX_* gelten weiter.
def _env(neu: str, alt: str, standard: str) -> str:
    return os.getenv(neu) or os.getenv(alt) or standard


OMLX_BASE_URL = _env("MODELL_URL", "OMLX_BASE_URL", "http://127.0.0.1:8000/v1")
OMLX_API_KEY = _env("MODELL_KEY", "OMLX_API_KEY", "")
OMLX_MODEL = _env("MODELL", "OMLX_MODEL", "mlx-community/Qwen4-35B-A3B-oQ4e-mtp")

# Antworten im Chat (leer = derselbe Server und dasselbe Modell wie oben)
CHAT_BASE_URL = os.getenv("CHAT_BASE_URL", "") or OMLX_BASE_URL
CHAT_API_KEY = os.getenv("CHAT_API_KEY", "") or OMLX_API_KEY
CHAT_MODEL = os.getenv("CHAT_MODEL", "") or OMLX_MODEL

# Bilder beim Einlesen: Tabellen (OKF_VISION_MODEL) und Abbildungen (OKF_VISION_DESC_MODEL).
# Leer = MODELL.
OKF_VISION_MODEL = os.getenv("OKF_VISION_MODEL", "")
OKF_VISION_DESC_MODEL = os.getenv("OKF_VISION_DESC_MODEL", "")

# Wo die eingelesenen Arbeitsbereiche liegen
DATEN = Path(os.path.expanduser(os.getenv("OFFLINE_RAG_DATEN", "~/offline-rag-daten")))
