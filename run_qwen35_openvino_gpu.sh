#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="$SCRIPT_DIR/.localdeps/intel-gpu-runtime-26.35/root"

export OCL_ICD_VENDORS="$SCRIPT_DIR/.localdeps/intel-gpu-runtime-26.35/icd-local"
export LD_LIBRARY_PATH="$RUNTIME_DIR/usr/lib/x86_64-linux-gnu:$RUNTIME_DIR/usr/lib/x86_64-linux-gnu/intel-opencl:$RUNTIME_DIR/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

exec "$SCRIPT_DIR/.venv-openvino/bin/python" "$SCRIPT_DIR/run_qwen35_openvino.py" --device GPU "$@"
