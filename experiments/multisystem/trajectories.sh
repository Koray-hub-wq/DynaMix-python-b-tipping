#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
output_args=()
if [[ -n "${TRAJECTORY_OUTPUT_ROOT:-}" ]]; then output_args=(--output-root "$TRAJECTORY_OUTPUT_ROOT"); fi
exec "$PYTHON" "$SCRIPT_DIR/evaluate_trajectories.py" --data-root "$DATA_ROOT" "${run_args[@]}" \
  --gpu-id "$GPU_ID" "${gpu_args[@]}" "${output_args[@]}" "$@"
