#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

exec "$ROOT_DIR/llama.cpp/build/bin/llama-cli" \
  -hf bartowski/Qwen_Qwen3.5-9B-GGUF:Q4_0 \
  -t 6 -tb 6 -c 4096 \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --jinja "$@"
