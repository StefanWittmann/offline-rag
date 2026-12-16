#!/bin/zsh
# Splash mit Qwen 4 (4 Bit) und Bildern starten, im Vordergrund. Stoppen mit Ctrl-C.
#   SPLASH_MODEL_DIR  Ordner mit den oQ-Gewichten plus tokenizer.json (siehe README, „Splash statt oMLX“)
#   SPLASH_PORT       Standard 8000
# Ohne --language-only: offline-rag liest Tabellen und Abbildungen mit dem Bildteil des Modells.
set -eu
M=${SPLASH_MODEL:-mlx-community/Qwen4-35B-A3B-oQ4e-mtp}
DIR=${SPLASH_MODEL_DIR:-$HOME/offline-rag-modelle/qwen4-oq4e}
[ -f "$DIR/tokenizer.json" ] || DIR=$HOME/private_repos/splash/models/qwen4-oq-shim   # älterer Ort auf dem Studio-Mac
DRAFT=$(ls -d $HOME/.cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/* 2>/dev/null | tail -1)
BIN=$(command -v splash-m1 || command -v splash || true)
[ -n "$BIN" ] || { echo "Splash fehlt (brew install incoai/tap/splash oder splash-m1)."; exit 1; }
[ -f "$DIR/tokenizer.json" ] || { echo "Modellordner fehlt oder ohne tokenizer.json: $DIR"; exit 1; }
[ -n "$DRAFT" ] || { echo "Draft fehlt: uvx --from huggingface_hub hf download RadixArk/Qwen4-35B-A3B-Dflash2"; exit 1; }
exec "$BIN" serve --model "$M" --model-dir "$DIR" --draft-model "$DRAFT" --offline \
  --port "${SPLASH_PORT:-8000}" --max-concurrent-requests 1 --max-context 128K --idle-release 30m "$@"
