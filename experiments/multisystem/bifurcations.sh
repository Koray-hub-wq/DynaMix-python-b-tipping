#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
output_args=()
if [[ -n "${OUTPUT_ROOT:-}" ]]; then output_args=(--output-root "$OUTPUT_ROOT"); fi
if [[ -n "${BIFURCATION_GPUS:-}" ]]; then
  read -r -a gpu_pool <<< "${BIFURCATION_GPUS//,/ }"
  gpu_args=(--gpu-ids "${gpu_pool[@]}")
fi
exec "$PYTHON" "$SCRIPT_DIR/bifurcations.py" --data-root "$DATA_ROOT" "${run_args[@]}" \
  --gpu-id "$GPU_ID" "${gpu_args[@]}" "${output_args[@]}" "$@"
