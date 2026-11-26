#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p benchmark-logs

models=(
  'bartowski/microsoft_Phi-4-mini-instruct-GGUF:Q4_K_M'
  'openbmb/MiniCPM3-4B-GGUF:Q4_K_M'
  'bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M'
)

for model in "${models[@]}"; do
  safe_name=${model//[^[:alnum:]]/_}
  log="benchmark-logs/${safe_name}.log"
  printf '=== %s ===\n' "$model" | tee "$log"
  ./llama.cpp/build/bin/llama-bench \
    -hf "$model" -p 512 -n 128 -t 6 -fa off -r 2 -o md \
    2>&1 | tee -a "$log"
done
