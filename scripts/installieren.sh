#!/bin/sh
# Einrichtung von offline-rag auf einem Mac mit Apple Silicon.
# Fragt vor jedem großen Schritt (Downloads, Installationen) nach.
set -eu
cd "$(dirname "$0")/.."

frage() { printf '%s [j/N] ' "$1"; read -r a; [ "$a" = "j" ] || [ "$a" = "J" ]; }

echo "== 1. Rechner"
if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "offline-rag braucht einen Mac mit Apple Silicon (M1 oder neuer)."; exit 1
fi
mem=$(( $(sysctl -n hw.memsize) / 1073741824 ))
echo "   macOS $(sw_vers -productVersion), $(sysctl -n machdep.cpu.brand_string), ${mem} GB"
[ "$mem" -lt 32 ] && echo "   Achtung: Qwen 4 35B in 4 Bit braucht etwa 20 GB. Unter 32 GB wird es eng."

echo "== 2. uv (Python-Umgebung)"
if ! command -v uv >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1 && frage "   uv fehlt. Mit Homebrew installieren?"; then
    brew install uv
  elif frage "   uv fehlt. Mit dem offiziellen Installer von astral.sh installieren?"; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    PATH="$HOME/.local/bin:$PATH"
  else
    echo "   Ohne uv geht es nicht: https://docs.astral.sh/uv/"; exit 1
  fi
fi
uv sync --frozen 2>/dev/null || uv sync
echo "   Python-Pakete installiert."

echo "== 3. Einstellungen"
if [ ! -f .env ]; then cp .env.beispiel .env; echo "   .env angelegt (Variante A: oMLX)."; else echo "   .env vorhanden."; fi

echo "== 4. Modellserver Splash"
if command -v splash-m1 >/dev/null 2>&1 || command -v splash >/dev/null 2>&1; then
  echo "   Splash gefunden: $( (splash-m1 --version || splash --version) 2>/dev/null | head -1)"
else
  echo "   Splash fehlt."
  echo "   M3 oder neuer:  brew install incoai/tap/splash"
  echo "   M1 und M2:      inoffizielle Portierung splash-m1, https://github.com/paperniuk/splash"
  echo "                   (Installer und Prüfsummen laut Release-Notes prüfen)"
fi

echo "== 5. Modell Qwen4-35B-A3B-oQ4e-mtp für Splash (etwa 21 GB)"
if [ -f "$HOME/offline-rag-modelle/qwen4-oq4e/tokenizer.json" ]; then
  echo "   schon da: ~/offline-rag-modelle/qwen4-oq4e"
elif frage "   Jetzt laden und den Modellordner einrichten?"; then
  scripts/splash-modell-einrichten.sh
else
  echo "   übersprungen. Später: scripts/splash-modell-einrichten.sh"
fi

echo "== 6. Prüfen"
uv run offline-rag pruefen || echo "   In einem eigenen Terminal scripts/splash-starten.sh, dann: uv run offline-rag pruefen"
echo
echo "Fertig. Chat-Seite: uv run offline-rag web   →   http://127.0.0.1:8765"
