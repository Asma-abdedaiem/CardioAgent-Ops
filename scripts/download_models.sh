#!/usr/bin/env bash
# Download the embedding model once, into models/ (git-ignored).
# The orchestrator and the indexer both load it from there, fully offline.
set -euo pipefail

MODEL_ID="intfloat/multilingual-e5-small"
REVISION="${E5_REVISION:-main}"   # replace main with a commit hash to pin the version
DEST="models/multilingual-e5-small"

pip install -q -U huggingface_hub
hf download "$MODEL_ID" --revision "$REVISION" --local-dir "$DEST" \
  --include "config.json" "model.safetensors" "modules.json" \
            "sentence_bert_config.json" "sentencepiece.bpe.model" \
            "special_tokens_map.json" "tokenizer.json" "tokenizer_config.json" \
            "1_Pooling/*"
echo "Model saved to $DEST"