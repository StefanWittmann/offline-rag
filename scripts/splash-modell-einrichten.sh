#!/bin/zsh
# Modellordner für Splash: Qwen4-35B-A3B-oQ4e-mtp (Gewichte, etwa 20 GB) mit tokenizer.json aus
# mlx-community/Qwen4-35B-A3B-4bit (nur Tokenizer-Dateien) und dem Draft-Modell DFlash2 (0,8 GB).
# Die oQ-Gewichte bringen nur einen tiktoken-Tokenizer mit, den Splash nicht lädt.
#   scripts/splash-modell-einrichten.sh [ZIELORDNER]     Standard: ~/offline-rag-modelle/qwen4-oq4e
set -eu
GEWICHTE=${OQ_ORDNER:-$HOME/.omlx/models/mlx-community/Qwen4-35B-A3B-oQ4e-mtp}
ZIEL=${1:-$HOME/offline-rag-modelle/qwen4-oq4e}
HF=(uvx --from huggingface_hub hf)

if [ ! -f "$GEWICHTE/model.safetensors.index.json" ]; then
  echo "== oQ-Gewichte laden (etwa 20 GB) nach $GEWICHTE"
  $HF download mlx-community/Qwen4-35B-A3B-oQ4e-mtp --local-dir "$GEWICHTE"
fi
TOK=$HOME/offline-rag-modelle/qwen4-4bit-tokenizer
echo "== Tokenizer-Dateien aus mlx-community/Qwen4-35B-A3B-4bit"
$HF download mlx-community/Qwen4-35B-A3B-4bit tokenizer.json tokenizer_config.json vocab.json merges.txt \
  chat_template.jinja --local-dir "$TOK"
echo "== Draft-Modell RadixArk/Qwen4-35B-A3B-Dflash2 (Hugging-Face-Zwischenspeicher)"
$HF download RadixArk/Qwen4-35B-A3B-Dflash2 >/dev/null

mkdir -p "$ZIEL"
for f in "$GEWICHTE"/model-*.safetensors "$GEWICHTE"/{config.json,generation_config.json,preprocessor_config.json,model.safetensors.index.json}; do
  ln -sf "$f" "$ZIEL/${f:t}"
done
for f in tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja; do
  cp "$TOK/$f" "$ZIEL/$f"
done
echo "Fertig: $ZIEL"
echo "Start: SPLASH_MODEL_DIR=$ZIEL scripts/splash-starten.sh"
