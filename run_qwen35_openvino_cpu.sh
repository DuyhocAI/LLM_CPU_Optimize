#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

exec "$SCRIPT_DIR/.venv-openvino/bin/python" "$SCRIPT_DIR/run_qwen35_openvino.py" \
  --device CPU --threads 6 --assistant-tokens 2 "$@"
