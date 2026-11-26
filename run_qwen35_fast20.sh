#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

exec "$SCRIPT_DIR/.venv-openvino/bin/python" "$SCRIPT_DIR/run_qwen35_openvino.py" \
  --model "$SCRIPT_DIR/models/openvino-qwen35-4b-compact-vn-en" \
  --device CPU --threads 6 --assistant-tokens 2 --no-thinking "$@"
