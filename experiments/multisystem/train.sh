#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
exec "$PYTHON" "$SCRIPT_DIR/run.py" --data-root "$DATA_ROOT" "${run_args[@]}" \
  --gpu-id "$GPU_ID" "${gpu_args[@]}" "$@"
